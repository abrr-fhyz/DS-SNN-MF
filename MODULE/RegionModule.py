"""Simple regional measurements for PET and CT, the counterpart of the FreeSurfer volumes for MRI.

    PET  SUVR       cortical uptake / cerebellar uptake (the standard amyloid measure)
         PIB        1 for the PIB tracer, 0 for AV45 (their ratios are on different scales)
    CT   CSF        share of brain voxels in the fluid range
         Ventricle  mean intensity around the lateral ventricles (lower = more fluid)

Regions are fixed boxes in MNI millimetres (every scan is already on that grid), cut by the brain mask
of the paired MRI. They are rough, not a clinical-grade SUVR. A visit without the scan gets NaN.
"""
import functools

import numpy as np

from config import cfg
from MODULE.DataModule import Sequences, load_volume_tensor

_ORIGIN, _SPAN = (-78.0, -132.0, -96.0), (193.0, 229.0, 193.0)       # z, y, x of the MNI template in mm
# (|x| range, y range, z range)
CEREBELLUM = ((12, 42), (-78, -50), (-52, -34))
CORTEX = (((0, 12), (-72, -42), (22, 46)), ((5, 40), (30, 58), (0, 36)), ((48, 64), (-40, -5), (-22, 0)))
VENTRICLES = ((2, 22), (-40, 20), (8, 24))


@functools.lru_cache(maxsize=16)
def _box(shape, region) -> np.ndarray:
    z, y, x = np.meshgrid(*[o + np.arange(n) * s / n for o, s, n in zip(_ORIGIN, _SPAN, shape)], indexing='ij')
    (x0, x1), (y0, y1), (z0, z1) = region
    return (abs(x) >= x0) & (abs(x) <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)


def _mean(volume, mask) -> float:
    return float(volume[mask].mean()) if mask.any() else float('nan')


def pet_regions(volume: np.ndarray, brain: np.ndarray, tracer: str) -> list:
    if tracer not in ('AV45', 'PIB'):           # FDG falls with disease, amyloid tracers rise
        return [float('nan')] * 2
    cortex = np.mean([_mean(volume, _box(volume.shape, r) & brain) for r in CORTEX])
    return [cortex / max(_mean(volume, _box(volume.shape, CEREBELLUM) & brain), 1e-3), float(tracer == 'PIB')]


def ct_regions(volume: np.ndarray, brain: np.ndarray) -> list:
    values = volume[brain]
    return [float(((values > 0.02) & (values < 0.28)).mean()), _mean(volume, _box(volume.shape, VENTRICLES) & brain)]


def attach_regions(sequences: Sequences) -> Sequences:
    """Copy of ``sequences`` with ``pet_roi_raw`` / ``ct_roi_raw`` measured for every scan in use."""
    out = []
    for seq in sequences:
        visits = []
        for v in seq:
            v = dict(v)
            for s in ('pet', 'ct'):
                if cfg.uses(s) and v.get(f'{s}_id'):
                    volume = load_volume_tensor(v[f'{s}_id'], 1)[0].numpy()
                    brain = load_volume_tensor(v['mri_id'], 1)[0].numpy() > 0
                    values = pet_regions(volume, brain, v['pet_id'].split('_')[1]) if s == 'pet' else ct_regions(volume, brain)
                    v[f'{s}_roi_raw'] = np.asarray(values, dtype=np.float32)
            visits.append(v)
        out.append(visits)
    return out
