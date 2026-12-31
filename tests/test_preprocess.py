"""Preprocessing helpers that do not need SimpleITK / HD-BET."""
import inspect

import numpy as np
import pytest

from OtherModules import mri_preprocess as pre


def test_preprocess_defaults_to_one_session_hd_bet_chunks():
    assert inspect.signature(pre.run_preprocess).parameters['chunk'].default == 1
    assert inspect.signature(pre.run_preprocess).parameters['workers'].default == 1


def test_collapse_dynamic_means_last_third_of_frames():
    arr = np.stack([np.full((2, 2, 2), i, dtype=np.float32) for i in range(6)], axis=0)
    out = pre.collapse_dynamic(arr, frac=1.0 / 3.0)
    assert out.shape == (2, 2, 2) and np.allclose(out, 4.5)  # frames 4 and 5
    assert np.array_equal(pre.collapse_dynamic(out), out)


def test_pet_frames_are_chosen_by_time_not_by_count(tmp_path):
    raw = tmp_path / 'sub-OAS30001_ses-d0001_acq-AV45_pet.nii.gz'
    assert pre.pet_frame_weights(raw, 4) is None                          # no frame table: fall back
    rows = [(0, 40 * 60), (40 * 60, 15 * 60), (55 * 60, 15 * 60), (70 * 60, 5 * 60)]      # start, duration (s)
    raw.with_name(raw.name.replace('.nii.gz', '.tsv')).write_text(
        'Frame_Start\tFrame_mid_time\tFrame_duration\n' + ''.join(f'{s}\t0\t{d}\n' for s, d in rows))
    assert pre.pet_frame_weights(raw, 4).tolist() == [0.0, 5.0, 15.0, 0.0]          # AV45: 50-70 minutes
    assert pre.pet_frame_weights(raw, 5) is None


def test_apply_hu_window_clips():
    arr = np.array([-20.0, 40.0, 200.0], dtype=np.float32)
    out = pre.apply_hu_window(arr, (0.0, 80.0))
    assert out.tolist() == [0.0, 40.0, 80.0]


def test_intensity_normalise_is_per_subject_and_masks_background():
    rng = np.random.default_rng(0)
    data = rng.random((8, 8, 8)).astype(np.float32) * 500 + 100
    mask = np.zeros(data.shape, dtype=bool)
    mask[2:6, 2:6, 2:6] = True
    out = pre.intensity_normalise(data, mask, (1.0, 99.0))
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert (out[~mask] == 0).all() and out[mask].max() == 1.0
    assert np.array_equal(out, pre.intensity_normalise(data, mask, (1.0, 99.0)))


def test_intensity_normalise_degenerate_inputs():
    flat = np.ones((4, 4, 4), dtype=np.float32)
    assert (pre.intensity_normalise(flat, np.ones_like(flat, dtype=bool), (1.0, 99.0)) == 0).all()


def test_locate_finds_hd_bet_v1_and_v2_outputs(tmp_path):
    (tmp_path / 'A.nii.gz').write_bytes(b'')
    (tmp_path / 'A_bet.nii.gz').write_bytes(b'')
    (tmp_path / 'B.nii.gz').write_bytes(b'')
    (tmp_path / 'B_mask.nii.gz').write_bytes(b'')
    assert [p.name for p in pre._locate(tmp_path, 'A')] == ['A.nii.gz', 'A_bet.nii.gz']
    assert [p.name for p in pre._locate(tmp_path, 'B')] == ['B.nii.gz', 'B_mask.nii.gz']
    assert pre._locate(tmp_path, 'C') == (None, None)


def test_reference_grid_target_shape_is_not_needed_for_soft_gm_fallback():
    data = np.linspace(0, 1, 512, dtype=np.float32).reshape(8, 8, 8)
    gm = pre.soft_gm_map(data, data > 0.1)
    assert gm.shape == data.shape and gm.max() <= 1.0 and (gm[data <= 0.1] == 0).all()


def test_registration_recovers_a_rotated_off_centre_brain():
    sitk = pytest.importorskip('SimpleITK')
    z, y, x = np.mgrid[:48, :48, :48].astype(np.float32) - 24
    body = np.exp(-((z / 9) ** 2 + (y / 15) ** 2 + (x / 12) ** 2)) + np.exp(-(z ** 2 + (y - 8) ** 2 + x ** 2) / 12)
    fixed = sitk.GetImageFromArray(body.astype(np.float32))
    mask = sitk.GetImageFromArray((body > 0.05).astype(np.uint8))
    move = sitk.Euler3DTransform((24, 24, 24), 0.3, 0.0, 0.2, (6, -5, 4))
    big = sitk.Image(64, 64, 64, sitk.sitkFloat32)
    big.SetOrigin((-8, -8, -8))
    moving = sitk.Resample(fixed, big, move, sitk.sitkLinear, 0.0)
    moving_mask = sitk.Resample(mask, big, move, sitk.sitkNearestNeighbor, 0)
    warped, _ = pre.register_to_mni(moving, moving_mask, fixed, fixed)
    assert np.corrcoef(sitk.GetArrayFromImage(warped).ravel(), body.ravel())[0, 1] > 0.95


def test_pet_ct_is_redone_when_its_paired_mri_changes(tmp_path):
    assert not pre._paired_mri_changed(tmp_path, 'A')           # never processed: handled by the tensor check
    (tmp_path / 'meta.json').write_text('{"paired_mri": "A"}')
    assert not pre._paired_mri_changed(tmp_path, 'A')
    assert pre._paired_mri_changed(tmp_path, 'B')


def test_force_never_reprocesses_an_mri_whose_raw_scan_is_gone(tmp_path, monkeypatch):
    for sid in ('RAW', 'GONE'):
        (tmp_path / sid).mkdir()
        (tmp_path / sid / pre.processed_tensor_path(sid).name).write_bytes(b'')
    seen = []
    monkeypatch.setattr(pre, '_sitk', lambda: None)
    monkeypatch.setattr(pre.shutil, 'which', lambda _: 'hd-bet')
    monkeypatch.setattr(pre, 'fetch_mni_template', lambda: 'template')
    monkeypatch.setattr(pre, 'discover_sessions', lambda: [('RAW', tmp_path / 'scans' / 'T1w.nii.gz'),
                                                           ('GONE', tmp_path / 'GONE' / 't1.nii.gz')])
    monkeypatch.setattr(pre, 'skull_strip_batch',
                        lambda batch, _: {mid: (seen.append(mid), None, 'stop here') for mid, _raw in batch})
    pre._run_mri_preprocess(tmp_path, False, True, 0, None, 1, 1)
    assert seen == ['RAW']
