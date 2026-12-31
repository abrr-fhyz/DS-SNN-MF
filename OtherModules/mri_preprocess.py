"""Offline OASIS-3 imaging preprocessing (run once before training).

MRI
---
  1. Load the raw T1 preserving NIfTI affine, orientation and spacing.
  2. Skull-strip with HD-BET on GPU. No fallback: a failure is recorded in the run summary.
  3. N4 bias-field correction inside the HD-BET brain mask (SimpleITK).
  4. Multiresolution Mattes-MI rigid + *affine* registration to the TemplateFlow
     ``MNI152NLin2009cAsym`` 1 mm T1w brain, on the true physical grids.
  5. One resample onto a FIXED MNI reference grid (identical for every subject and split).
  6. Per-subject intensity normalisation and an optional soft GM channel.

PET / CT (no skull-strip)
-------------------------
  PET: collapse a 4D series to the mean of the last third of frames, then rigid + affine to MNI
  (paired T1 in MNI if that MRI is already processed).
  CT: clip to a brain HU window, then the same registration, scored on the whole image. Bone is kept.

Output per session ``<MRI_PROCESSED_DIR>/<session_id>/``:
    tensor_DxHxW.pt; MRI also writes t1.nii.gz, mask.nii.gz, [gm.nii.gz], meta.json

Usage (from the project root)::

    python -m OtherModules.mri_preprocess                          # everything still missing
    python -m OtherModules.mri_preprocess --modality ct --force    # redo one modality

Requires nibabel, SimpleITK, templateflow. MRI also needs the ``hd-bet`` CLI on PATH.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config import cfg
from MODULE.DataModule import load_dataset, processed_tensor_path

HD_BET_DEVICE = os.environ.get('HD_BET_DEVICE', 'cuda:0')
TEMPLATE_SPEC = dict(template='MNI152NLin2009cAsym', resolution=1, desc='brain', suffix='T1w', extension='.nii.gz')
_HD_BET_UNKNOWN_FLAG = ('unrecognized arguments', 'invalid choice', 'unknown option', 'no such option')


def _sitk():
    try:
        import SimpleITK as sitk
    except ImportError as e:
        raise SystemExit("SimpleITK is required (pip install SimpleITK)") from e
    return sitk


# ──────────────────────────────────────────────────────────────
# I/O
# ──────────────────────────────────────────────────────────────

def _read(path: Path, pixel=None):
    sitk = _sitk()
    return sitk.ReadImage(str(path), pixel or sitk.sitkFloat32)


def _nib_affine(img) -> np.ndarray:
    """SimpleITK (LPS) geometry → nibabel RAS affine."""
    direction = np.array(img.GetDirection()).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = direction * np.array(img.GetSpacing())
    affine[:3, 3] = img.GetOrigin()
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine


def _write(img, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _sitk().WriteImage(img, str(path))


def discover_sessions() -> List[Tuple[str, Path]]:
    """Unique (mri_id, raw scan) pairs of the active dataset, in stable order."""
    seen: Dict[str, Path] = {}
    for sequence in load_dataset():
        for visit in sequence:
            seen.setdefault(str(visit['mri_id']), Path(visit['mri_path']))
    return list(seen.items())


def discover_attached(id_key: str, path_key: str) -> List[Tuple[str, Path, Optional[str]]]:
    """Unique attached PET/CT sessions: (session_id, raw path, paired mri_id)."""
    seen: Dict[str, Tuple[Path, Optional[str]]] = {}
    for sequence in load_dataset():
        for visit in sequence:
            sid, path = visit.get(id_key), visit.get(path_key)
            if sid and path:
                seen.setdefault(str(sid), (Path(path), visit.get('mri_id')))
    return [(sid, raw, None if mri is None else str(mri)) for sid, (raw, mri) in seen.items()]


def collapse_dynamic(arr: np.ndarray, frac: Optional[float] = None) -> np.ndarray:
    """If 4D ``(T, Z, Y, X)``, mean of the last ``frac`` of frames; otherwise return as-is."""
    if arr.ndim != 4:
        return arr
    frac = cfg.PET_LATE_FRAME_FRAC if frac is None else frac
    t = arr.shape[0]
    n_keep = max(int(round(t * frac)), 1)
    start = max(t - n_keep, 0)
    return arr[start:].mean(axis=0).astype(np.float32)


def pet_frame_weights(raw: Path, n_frames: int) -> Optional[np.ndarray]:
    """Minutes each frame spends inside the tracer's standard window (``cfg.PET_WINDOW_MIN``), read from
    the ``.tsv`` beside the scan. None if there is no table or the scan does not cover the window."""
    window = next((w for t, w in cfg.PET_WINDOW_MIN.items() if f'_{t}_' in str(raw) or f'acq-{t}' in str(raw)), None)
    table = Path(str(raw).replace('.nii.gz', '').replace('.nii', '') + '.tsv')
    if window is None or not table.exists():
        return None
    rows = np.genfromtxt(table, delimiter='\t', skip_header=1, ndmin=2)
    if len(rows) != n_frames:
        return None
    start = rows[:, 0] / 60.0
    inside = np.clip(np.minimum(start + rows[:, 2] / 60.0, window[1]) - np.maximum(start, window[0]), 0.0, None)
    return inside if np.isfinite(inside).all() and inside.sum() > 0 else None


def apply_hu_window(arr: np.ndarray, window: Optional[Tuple[float, float]] = None) -> np.ndarray:
    lo, hi = window or cfg.CT_HU_WINDOW
    return np.clip(arr, lo, hi).astype(np.float32)


# ──────────────────────────────────────────────────────────────
# Template and reference grid
# ──────────────────────────────────────────────────────────────

def fetch_mni_template() -> Path:
    try:
        from templateflow import api as tflow
    except ImportError as e:
        raise SystemExit("templateflow is required (pip install templateflow)") from e
    path = tflow.get(**TEMPLATE_SPEC)
    if isinstance(path, list):
        if not path:
            raise SystemExit(f"TemplateFlow returned no file for {TEMPLATE_SPEC}")
        path = path[0]
    return Path(str(path))


def build_reference_grid(template_img, target_shape: Tuple[int, int, int]):
    """Fixed MNI grid with the template's FOV at ``target_shape`` (numpy D, H, W order)."""
    sitk = _sitk()
    size = template_img.GetSize()                      # (X, Y, Z)
    if tuple(target_shape) == (size[2], size[1], size[0]):
        return template_img
    target = (int(target_shape[2]), int(target_shape[1]), int(target_shape[0]))
    ref = sitk.Image(target, template_img.GetPixelID())
    ref.SetOrigin(template_img.GetOrigin())
    ref.SetDirection(template_img.GetDirection())
    ref.SetSpacing(tuple(s * n / t for s, n, t in zip(template_img.GetSpacing(), size, target)))
    return ref


@functools.lru_cache(maxsize=2)
def _template(template_path: str, target_shape: Tuple[int, int, int]):
    fixed = _read(Path(template_path))
    return fixed, build_reference_grid(fixed, target_shape)


# ──────────────────────────────────────────────────────────────
# Skull stripping (batched HD-BET)
# ──────────────────────────────────────────────────────────────

def _hd_bet_device() -> str:
    device = HD_BET_DEVICE.strip().lower()
    return f'cuda:{device}' if device.isdigit() else device


def _stream_command(cmd: List[str]) -> Tuple[int, str]:
    """Run ``cmd``, print stdout/stderr live, and return ``(returncode, combined output)``."""
    print(' ', ' '.join(cmd), flush=True)
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    chunks: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end='', flush=True)
        chunks.append(line)
    return proc.wait(), ''.join(chunks)


def _run_hd_bet(src: Path, dst: Path) -> None:
    """Call HD-BET on a file or a folder. TTA is off so an 8 GB GPU can finish."""
    if shutil.which('hd-bet') is None:
        raise RuntimeError("hd-bet not found on PATH")
    base = ['hd-bet', '-i', str(src), '-o', str(dst), '-device', _hd_bet_device()]
    last_err = ''
    # v2 first (--save_bet_mask, --disable_tta), then drop unknown flags, then v1.
    for extra in (['--save_bet_mask', '--disable_tta'], ['--save_bet_mask'], ['--disable_tta'], []):
        code, output = _stream_command(base + extra)
        if code == 0:
            return
        last_err = output.strip() or f'exit {code}'
        if not any(flag in last_err.lower() for flag in _HD_BET_UNKNOWN_FLAG):
            break
    raise RuntimeError(f"hd-bet call failed: {last_err}")


def _locate(out_dir: Path, mid: str) -> Tuple[Optional[Path], Optional[Path]]:
    """Brain and mask files HD-BET wrote for ``mid`` (v2: *_bet, v1: *_mask)."""
    brain = out_dir / f'{mid}.nii.gz'
    mask = next((p for p in (out_dir / f'{mid}_bet.nii.gz', out_dir / f'{mid}_mask.nii.gz') if p.exists()), None)
    return (brain if brain.exists() else None), mask


def skull_strip_batch(sessions: List[Tuple[str, Path]], workdir: Path
                      ) -> Dict[str, Tuple[Optional[Path], Optional[Path], Optional[str]]]:
    """Skull-strip every session. One session uses HD-BET's file path; several share a folder call.

    Returns ``{mri_id: (brain, mask, error)}``. An HD-BET crash is recorded on the batch and
    does not abort the rest of preprocess.
    """
    sitk = _sitk()
    in_dir, out_dir = workdir / 'in', workdir / 'out'
    in_dir.mkdir(), out_dir.mkdir()
    results: Dict[str, Tuple[Optional[Path], Optional[Path], Optional[str]]] = {}
    staged: List[str] = []
    for mid, raw in sessions:
        try:
            sitk.WriteImage(_ensure_3d(_read(raw)), str(in_dir / f'{mid}.nii.gz'))
            staged.append(mid)
        except Exception as exc:  # noqa: BLE001
            results[mid] = (None, None, f"cannot read {raw}: {exc}")
    batch_err: Optional[str] = None
    if staged:
        try:
            if len(staged) == 1:
                mid = staged[0]
                _run_hd_bet(in_dir / f'{mid}.nii.gz', out_dir / f'{mid}.nii.gz')
            else:
                _run_hd_bet(in_dir, out_dir)
        except Exception as exc:  # noqa: BLE001
            batch_err = str(exc)
    listing = sorted(p.name for p in out_dir.iterdir())[:8] if out_dir.exists() else []
    for mid in staged:
        brain, mask = _locate(out_dir, mid)
        if brain and mask:
            results[mid] = (brain, mask, None)
        else:
            results[mid] = (None, None, batch_err or
                            f"hd-bet produced no brain/mask for {mid}; out dir has {listing}")
    return results


# ──────────────────────────────────────────────────────────────
# Per-subject processing
# ──────────────────────────────────────────────────────────────

def n4_bias_correct(img, mask):
    corrector = _sitk().N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 40, 30])
    try:
        return corrector.Execute(img, mask)
    except RuntimeError as exc:
        print(f"  [warn] N4 failed ({exc}); using uncorrected volume")
        return img


def register_to_mni(brain_img, brain_mask, fixed_img, reference_img, mask_metric: bool = True):
    """Rigid then affine Mattes-MI registration to MNI, resampled once onto the reference grid.

    The rigid stage starts from both the image centres and the centres of mass and keeps the better
    fit; a direct affine from the image centres alone left many scans zoomed, rotated or off-grid.
    ``mask_metric`` scores the fit inside ``brain_mask`` only. Turn it off for CT: its foreground mask
    includes skull and table, and the masked score then rewards pushing the head off the grid.
    """
    sitk = _sitk()

    def run(initial):
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.2, cfg.SEED)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=80,
                                          convergenceMinimumValue=1e-6, convergenceWindowSize=10)
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetInitialTransform(initial, inPlace=True)
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([2, 1, 0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        if mask_metric:
            reg.SetMetricMovingMask(brain_mask)
        reg.Execute(fixed_img, brain_img)
        return reg.GetMetricValue(), initial          # metric is negative MI: lower is better

    centre = sitk.CenteredTransformInitializerFilter
    fits = []
    for mode in (centre.GEOMETRY, centre.MOMENTS):
        start = sitk.CenteredTransformInitializer(fixed_img, brain_img, sitk.Euler3DTransform(), mode)
        try:
            fits.append(run(sitk.Euler3DTransform(start)))
        except RuntimeError:                          # this start has no overlap; the other may
            continue
    if not fits:
        raise RuntimeError("rigid registration failed from every starting point")
    rigid = min(fits, key=lambda fit: fit[0])[1]
    tx = sitk.AffineTransform(3)
    tx.SetCenter(rigid.GetCenter())
    tx.SetMatrix(rigid.GetMatrix())
    tx.SetTranslation(rigid.GetTranslation())
    _, tx = run(tx)
    warped = sitk.Resample(brain_img, reference_img, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    warped_mask = sitk.Resample(brain_mask, reference_img, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return warped, warped_mask


def _ensure_3d(img, raw: Optional[Path] = None):
    """Collapse a 4D SimpleITK image to 3D; pass 3D through. ``raw`` is the PET file, for its frame times."""
    sitk = _sitk()
    dim = img.GetDimension()
    arr = sitk.GetArrayFromImage(img)
    if arr.ndim == 3:
        return img
    if arr.ndim != 4:
        raise RuntimeError(f"expected 3D or 4D image, got array ndim={arr.ndim}")
    weights = pet_frame_weights(raw, len(arr)) if raw else None
    collapsed = collapse_dynamic(arr) if weights is None else np.average(arr[weights > 0], axis=0, weights=weights[weights > 0])
    out = sitk.GetImageFromArray(collapsed.astype(np.float32))
    out.SetSpacing(img.GetSpacing()[:3])
    out.SetOrigin(img.GetOrigin()[:3])
    direction = np.array(img.GetDirection()).reshape(dim, dim)
    out.SetDirection(tuple(direction[:3, :3].ravel()))
    return out


def _foreground_mask(img):
    sitk = _sitk()
    arr = sitk.GetArrayFromImage(img)
    if arr.size == 0:
        mask = np.ones(arr.shape, dtype=np.uint8)
    else:
        mask = (arr > np.percentile(arr, 10)).astype(np.uint8)
        if int(mask.sum()) == 0:
            mask[:] = 1
    out = sitk.GetImageFromArray(mask)
    out.CopyInformation(img)
    return out


def intensity_normalise(data: np.ndarray, mask: np.ndarray, pct: Tuple[float, float]) -> np.ndarray:
    """Per-subject percentile clip and [0, 1] rescale inside the mask; background zeroed."""
    brain = data[mask] if mask.any() else data.ravel()
    if brain.size == 0:
        return np.zeros_like(data, dtype=np.float32)
    lo, hi = np.percentile(brain, [float(pct[0]), float(pct[1])])
    if hi <= lo:
        return np.zeros_like(data, dtype=np.float32)
    return ((np.clip(data, lo, hi) - lo) / (hi - lo) * mask).astype(np.float32)


def soft_gm_map(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Soft grey-matter map from a 3-cluster (CSF/GM/WM) k-means on the subject's own brain voxels."""
    gm = np.zeros_like(data, dtype=np.float32)
    vox = data[mask].astype(np.float64) if mask.any() else np.array([])
    if vox.size == 0 or vox.std() < 1e-6:
        return gm
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=3, n_init=10, random_state=0)
        labels = km.fit_predict(vox.reshape(-1, 1))
        centers = km.cluster_centers_.ravel()
        order = np.argsort(centers)                       # CSF, GM, WM
        gm_id = int(order[1])
        d_gm = np.abs(vox - centers[gm_id])
        d_other = np.minimum(np.abs(vox - centers[order[0]]), np.abs(vox - centers[order[2]]))
        soft = 1.0 / (1.0 + d_gm / (d_other + 1e-6))
        soft = soft * (labels == gm_id) + soft * 0.35 * (labels != gm_id)
        gm[mask] = (soft / (soft.max() + 1e-8)).astype(np.float32)
        return gm
    except Exception:  # noqa: BLE001  (percentile fallback below)
        lo, hi = np.percentile(vox, [35.0, 70.0])
        mid, width = 0.5 * (lo + hi), max((hi - lo) * 0.5, 1e-6)
        soft = np.exp(-0.5 * ((np.clip(data, lo, hi) - mid) / width) ** 2) * mask
        return (soft / (soft.max() + 1e-8)).astype(np.float32)


def finish_session(job: dict) -> dict:
    """N4 → registration → normalisation → save, for one skull-stripped session."""
    sitk = _sitk()
    mid, out_dir, shape = job['mri_id'], Path(job['out_dir']), tuple(job['target_shape'])
    try:
        fixed, reference = _template(job['template_path'], shape)
        brain = _read(job['brain'])
        mask = _read(job['mask'], sitk.sitkUInt8)
        stats = sitk.StatisticsImageFilter()
        stats.Execute(mask)
        if stats.GetSum() <= 0:
            raise RuntimeError("hd-bet produced an empty brain mask")

        warped, warped_mask = register_to_mni(n4_bias_correct(brain, mask), mask, fixed, reference)
        t1_mask = sitk.GetArrayFromImage(warped_mask).astype(bool)
        if not t1_mask.any():
            raise RuntimeError("empty brain mask after resampling to MNI grid")
        t1 = intensity_normalise(sitk.GetArrayFromImage(warped).astype(np.float32), t1_mask,
                                 cfg.MRI_PERCENTILE_CLIP)
        channels, gm = [t1], None
        if job['use_gm']:
            gm = soft_gm_map(t1, t1_mask) * t1_mask
            channels.append((gm / gm.max() if gm.max() > 0 else gm).astype(np.float32))

        def as_image(arr):
            img = sitk.GetImageFromArray(arr.astype(np.float32))
            img.CopyInformation(reference)
            return img

        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(torch.from_numpy(np.stack(channels)), job['tensor_path'])
        _write(as_image(t1), out_dir / 't1.nii.gz')
        _write(as_image(t1_mask.astype(np.float32)), out_dir / 'mask.nii.gz')
        if gm is not None:
            _write(as_image(channels[1]), out_dir / 'gm.nii.gz')
        (out_dir / 'meta.json').write_text(json.dumps({
            'raw': job['raw'], 'shape': list(shape), 'channels': ['t1'] + (['gm'] if gm is not None else []),
            'skull_strip': 'hd-bet', 'hd_bet_device': HD_BET_DEVICE, 'n4': True,
            'registration': 'sitk_affine_mattes_mi_multires', 'template': TEMPLATE_SPEC,
            'reference_grid': {'size_xyz': list(reference.GetSize()), 'spacing_xyz': list(reference.GetSpacing()),
                               'origin_xyz': list(reference.GetOrigin()),
                               'direction': list(reference.GetDirection())},
            'nifti_affine_ras': _nib_affine(reference).tolist()}, indent=2))
        return {'mri_id': mid, 'status': 'ok'}
    except Exception as exc:  # noqa: BLE001
        return {'mri_id': mid, 'status': 'fail', 'raw': job['raw'], 'error': str(exc)}


def finish_plain_session(job: dict) -> dict:
    """Affine PET or CT onto the MNI reference grid (no skull-strip)."""
    sitk = _sitk()
    sid, out_dir, shape = job['session_id'], Path(job['out_dir']), tuple(job['target_shape'])
    try:
        img = _ensure_3d(_read(job['raw']), Path(job['raw']) if job['kind'] == 'pet' else None)
        if job['kind'] == 'ct':
            windowed = sitk.GetImageFromArray(apply_hu_window(sitk.GetArrayFromImage(img)))
            windowed.CopyInformation(img)
            img = windowed
        if job.get('fixed_path') and Path(job['fixed_path']).exists():
            fixed = reference = _read(Path(job['fixed_path']))
        else:
            fixed, reference = _template(job['template_path'], shape)
        warped, warped_mask = register_to_mni(img, _foreground_mask(img), fixed, reference,
                                              mask_metric=job['kind'] != 'ct')
        data = sitk.GetArrayFromImage(warped).astype(np.float32)
        mask_np = sitk.GetArrayFromImage(warped_mask).astype(bool)
        if not mask_np.any():
            mask_np = np.abs(data) > 0
        norm = intensity_normalise(data, mask_np, cfg.MRI_PERCENTILE_CLIP)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(torch.from_numpy(norm[None].astype(np.float32)), job['tensor_path'])
        def as_image(arr):
            out = sitk.GetImageFromArray(arr.astype(np.float32))
            out.CopyInformation(reference)
            return out
        _write(as_image(norm), out_dir / f"{job['kind']}.nii.gz")
        _write(as_image(mask_np.astype(np.float32)), out_dir / 'mask.nii.gz')
        (out_dir / 'meta.json').write_text(json.dumps({
            'raw': job['raw'], 'kind': job['kind'], 'shape': list(shape),
            'paired_mri': job.get('mri_id'), 'skull_strip': None,
            'hu_window': list(cfg.CT_HU_WINDOW) if job['kind'] == 'ct' else None,
            'pet_window_min': cfg.PET_WINDOW_MIN if job['kind'] == 'pet' else None,
            'registration': 'sitk_affine_mattes_mi_multires', 'template': TEMPLATE_SPEC,
            'fixed': job.get('fixed_path') or job['template_path'],
        }, indent=2))
        return {'session_id': sid, 'status': 'ok'}
    except Exception as exc:  # noqa: BLE001
        return {'session_id': sid, 'status': 'fail', 'raw': job['raw'], 'error': str(exc)}


# ──────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────

def _run_mri_preprocess(out_dir: Path, use_gm: Optional[bool], force: bool, offset: int,
                        limit: Optional[int], chunk: int, workers: int) -> None:
    out_dir = Path(out_dir or cfg.MRI_PROCESSED_DIR)
    use_gm = cfg.MRI_USE_GM_CHANNEL if use_gm is None else use_gm
    shape = tuple(cfg.MRI_SHAPE)
    _sitk()
    if shutil.which('hd-bet') is None:
        raise SystemExit("hd-bet not found on PATH; it is the only skull-stripping method.")

    sessions = discover_sessions()
    if not sessions:
        raise SystemExit(f"No MRI sessions found for dataset '{cfg.DATASET}' under {cfg.spec.root}")
    end = offset + limit if limit is not None else len(sessions)
    window = sessions[offset:end]
    tensor_path = lambda mid: out_dir / mid / processed_tensor_path(mid).name  # noqa: E731
    # Raw scan deleted: ``raw`` is the processed image itself, so --force must not run on it again.
    pending = [(mid, raw) for mid, raw in window
               if not tensor_path(mid).exists() or (force and Path(raw).parent != out_dir / mid)]
    template_path = fetch_mni_template()
    print(f"Dataset {cfg.DATASET}: {len(sessions)} sessions | window [{offset}:{end}] = {len(window)} | "
          f"to process {len(pending)} | out {out_dir} | template {template_path} | hd-bet {HD_BET_DEVICE} | "
          f"chunk {chunk} workers {workers}")

    failures: List[dict] = []
    ok = 0
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for start in range(0, len(pending), chunk):
            batch = pending[start:start + chunk]
            print(f"[{offset + start + 1}-{offset + start + len(batch)}/{len(sessions)}] skull-stripping {len(batch)} session(s)")
            with tempfile.TemporaryDirectory() as td:
                try:
                    stripped = skull_strip_batch(batch, Path(td))
                except Exception as exc:  # noqa: BLE001
                    for mid, raw in batch:
                        failures.append({'mri_id': mid, 'raw': str(raw), 'error': str(exc)})
                        print(f"  {mid}: fail ({exc})")
                    continue
                jobs = []
                for mid, raw in batch:
                    brain, mask, error = stripped[mid]
                    if error:
                        failures.append({'mri_id': mid, 'raw': str(raw), 'error': error})
                        print(f"  {mid}: fail ({error})")
                        continue
                    jobs.append({'mri_id': mid, 'raw': str(raw), 'brain': str(brain), 'mask': str(mask),
                                 'out_dir': str(out_dir / mid), 'tensor_path': str(tensor_path(mid)),
                                 'template_path': str(template_path), 'target_shape': shape, 'use_gm': use_gm})
                for res in (pool.map(finish_session, jobs) if pool else map(finish_session, jobs)):
                    if res['status'] == 'ok':
                        ok += 1
                    else:
                        failures.append(res)
                    print(f"  {res['mri_id']}: {res['status']}" + (f" ({res['error']})" if res['status'] == 'fail' else ""))
    finally:
        if pool:
            pool.shutdown()

    skipped = len(window) - len(pending)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'preprocess_summary_{offset}_{end}.json').write_text(json.dumps({
        'dataset': cfg.DATASET, 'ok': ok, 'skip': skipped, 'fail': len(failures), 'offset': offset, 'end': end,
        'total_sessions': len(sessions), 'template': TEMPLATE_SPEC, 'template_path': str(template_path),
        'failures': failures}, indent=2))
    print(f"Done. ok={ok} skip={skipped} fail={len(failures)}")


def _paired_mri_changed(out_dir: Path, mri: Optional[str]) -> bool:
    """True if a processed PET/CT was aligned to a different MRI than the one it is attached to now."""
    meta = out_dir / 'meta.json'
    return meta.exists() and json.loads(meta.read_text()).get('paired_mri') != mri


def run_plain_preprocess(kind: str, out_dir: Path, force: bool = False, offset: int = 0,
                         limit: Optional[int] = None, workers: int = 1) -> None:
    id_key, path_key = ('pet_id', 'pet_path') if kind == 'pet' else ('ct_id', 'ct_path')
    sessions = discover_attached(id_key, path_key)
    if not sessions:
        print(f"No attached {kind.upper()} sessions under {cfg.spec.root}")
        return
    end = offset + limit if limit is not None else len(sessions)
    window = sessions[offset:end]
    tensor_path = lambda sid: out_dir / sid / processed_tensor_path(sid).name  # noqa: E731
    pending = [(sid, raw, mri) for sid, raw, mri in window if force or not tensor_path(sid).exists()
               or _paired_mri_changed(out_dir / sid, mri)]
    template_path = fetch_mni_template()
    print(f"{kind.upper()}: {len(sessions)} attached | window [{offset}:{end}] = {len(window)} | "
          f"to process {len(pending)} | out {out_dir}")
    jobs = []
    for sid, raw, mri in pending:
        paired = out_dir / str(mri) / 't1.nii.gz' if mri else None
        jobs.append({
            'session_id': sid, 'raw': str(raw), 'kind': kind, 'mri_id': mri,
            'out_dir': str(out_dir / sid), 'tensor_path': str(tensor_path(sid)),
            'template_path': str(template_path), 'target_shape': tuple(cfg.MRI_SHAPE),
            'fixed_path': str(paired) if paired and paired.exists() else None,
        })
    failures, ok = [], 0
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for res in (pool.map(finish_plain_session, jobs) if pool else map(finish_plain_session, jobs)):
            if res['status'] == 'ok':
                ok += 1
            else:
                failures.append(res)
            print(f"  {res['session_id']}: {res['status']}"
                  + (f" ({res['error']})" if res['status'] == 'fail' else ""))
    finally:
        if pool:
            pool.shutdown()
    skipped = len(window) - len(pending)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'preprocess_summary_{kind}_{offset}_{end}.json').write_text(json.dumps({
        'dataset': cfg.DATASET, 'kind': kind, 'ok': ok, 'skip': skipped, 'fail': len(failures),
        'offset': offset, 'end': end, 'total_sessions': len(sessions), 'failures': failures,
    }, indent=2))
    print(f"Done {kind}. ok={ok} skip={skipped} fail={len(failures)}")


def run_preprocess(out_dir: Optional[Path] = None, use_gm: Optional[bool] = None, force: bool = False,
                   offset: int = 0, limit: Optional[int] = None, chunk: int = 1, workers: int = 1,
                   modality: str = 'all') -> None:
    modality = str(modality or 'all').lower()
    if modality not in ('all', 'mri', 'pet', 'ct'):
        raise SystemExit(f"--modality must be all|mri|pet|ct, got {modality!r}")
    out_dir = Path(out_dir or cfg.MRI_PROCESSED_DIR)
    if modality in ('all', 'mri'):
        _run_mri_preprocess(out_dir, use_gm, force, offset, limit, chunk, workers)
    if modality in ('all', 'pet'):
        run_plain_preprocess('pet', out_dir, force=force, offset=offset, limit=limit, workers=workers)
    if modality in ('all', 'ct'):
        run_plain_preprocess('ct', out_dir, force=force, offset=offset, limit=limit, workers=workers)


def main() -> None:
    ap = argparse.ArgumentParser(description='OASIS-3 MRI/PET/CT preprocess (TemplateFlow MNI)')
    ap.add_argument('--dataset', choices=list(cfg.DATASETS), default=cfg.DATASET)
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument('--force', action='store_true', help='reprocess even if the tensor exists')
    ap.add_argument('--offset', type=int, default=0, help='start index into the session list')
    ap.add_argument('--limit', type=int, default=None, help='number of sessions from --offset')
    ap.add_argument('--chunk', type=int, default=1, help='sessions per HD-BET call (MRI); keep 1 on 8 GB GPUs')
    ap.add_argument('--workers', type=int, default=1, help='processes for N4 + registration')
    ap.add_argument('--no-gm', action='store_true', help='skip the GM channel')
    ap.add_argument('--modality', choices=['all', 'mri', 'pet', 'ct'], default='all')
    args = ap.parse_args()
    cfg.DATASET = args.dataset
    run_preprocess(out_dir=args.out_dir, use_gm=False if args.no_gm else None, force=args.force,
                   offset=args.offset, limit=args.limit, chunk=args.chunk, workers=args.workers,
                   modality=args.modality)


if __name__ == '__main__':
    main()
