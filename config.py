"""Single configuration object shared by every module.

Import the shared instance (``from config import cfg``) and change values at
runtime (e.g. ``cfg.DATASET = 'oasis3'``) before building datasets or models.
Dataset-specific values live in ``DATASETS`` and are read through ``cfg.spec``.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Tuple

import torch

ABLATION_SOURCES = ('mri', 'pet', 'ct', 'clinical')

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    root: Path
    clinical_cols: Tuple[str, ...]
    max_visits: int
    train_visits: str
    mri_roi_cols: Tuple[str, ...] = ()

class Config:
    """Hyperparameters and paths for the DS-SNN-MF pipeline."""

    # ── Task ──────────────────────────────────────────────────────────────
    CLASSES     = ['CN', 'MCI', 'AD']
    NUM_CLASSES = 3
    SEED        = 42
    NUM_WORKERS = 0

    # ── Data ──────────────────────────────────────────────────────────────
    DATASET    = 'oasis3'
    DATA_ROOT  = Path("data")
    OASIS3_DIR = DATA_ROOT / "oasis3"

    # CDR/MMSE are excluded from inputs (they define the label). Sex is a demographic;
    # eTIV/nWBV and the four ROI volumes (/ICV) are measured from the MRI by FreeSurfer.
    DATASETS: Dict[str, dict] = {
        'oasis3': dict(root=OASIS3_DIR, max_visits=8, train_visits='all',
                       clinical_cols=('Age', 'EDUC', 'MF', 'APOE4'),
                       mri_roi_cols=('eTIV', 'nWBV', 'Hippocampus', 'Amygdala', 'Entorhinal', 'InfLatVent')),
    }
    # Contrast runs only: extra clinical inputs that leak (or nearly leak) the label.
    #   ()                -> primary protocol (default)
    #   ('MMSE',)         -> + MMSE
    #   ('CDR', 'MMSE')   -> full leak
    LEAK_FEATURES: Tuple[str, ...] = ()
    TRAIN_VISITS = 'all'       # None → dataset default; 'last' | 'all' (sequence accumulation)

    OASIS3_CDR_FILE          = 'OASIS3_UDSb4_cdr.csv'
    OASIS3_DEMOGRAPHICS_FILE = 'OASIS3_demographics.csv'
    OASIS3_FREESURFER_FILE   = 'OASIS3_Freesurfer_output.csv'
    OASIS3_T1_GLOB           = '*T1w.nii*'
    OASIS3_PET_GLOB          = '*_pet.nii*'
    OASIS3_CT_GLOB           = '*_CT.nii*'
    OASIS3_PET_TRACERS       = ('AV45', 'PIB', 'FDG')
    MAX_CDR_GAP_DAYS         = 365
    PET_WINDOW_MIN           = {'AV45': (50.0, 70.0), 'PIB': (30.0, 60.0)}
    PET_LATE_FRAME_FRAC      = 1.0 / 3.0   # fallback without frame times: mean of the last third of frames
    CT_HU_WINDOW             = (0.0, 80.0)  # brain window on AC-CT


    # NOTE -> THIS IS A STEP TAKEN ONLY FOR ONE PARTICULAR DEVICE DUE TO LACK OF PROPER DATA. REMOVE THESE IF EXECUTING ELSEWHERE
    # ISSUE-> MRIs that failed the registration check (or are hippocampal slabs) and whose raw scans could not be downloaded again. The loader skips them; delete an id here once its scan has been replaced.
    OASIS3_EXCLUDED_MRI = (
        'OAS30038_MR_d1214', 'OAS30159_MR_d0110', 'OAS30194_MR_d6419', 'OAS30249_MR_d0091',
        'OAS30283_MR_d0797', 'OAS30318_MR_d2975', 'OAS30318_MR_d5075', 'OAS30369_MR_d2819',
        'OAS30452_MR_d0993', 'OAS30516_MR_d0225', 'OAS30541_MR_d2527', 'OAS30546_MR_d0530',
        'OAS30564_MR_d0000', 'OAS30564_MR_d0432', 'OAS30564_MR_d1664', 'OAS30655_MR_d0092',
        'OAS30660_MR_d0087', 'OAS30720_MR_d0069', 'OAS30720_MR_d0566', 'OAS30797_MR_d4575',
        'OAS30863_MR_d0171', 'OAS30867_MR_d0161', 'OAS30867_MR_d0647', 'OAS30964_MR_d0397',
        'OAS30990_MR_d1360', 'OAS31053_MR_d0057', 'OAS31092_MR_d0203', 'OAS31229_MR_d0025',
        'OAS31306_MR_d0028', 'OAS31416_MR_d0025',
    )

    MRI_SHAPE          = (96, 96, 96)
    PROCESSED_SUBDIR   = 'processed_v5'
    MRI_PERCENTILE_CLIP = (1.0, 98.0)
    MRI_USE_GM_CHANNEL = False

    # ── Splits ────────────────────────────────────────────────────────────
    SPLIT_SEED  = 42
    USE_CV      = True
    N_FOLDS     = 5
    REPEATS     = 1
    CV_VAL_FRAC = 0.15
    TRAIN_FRAC  = 0.70
    VAL_FRAC    = 0.15

    # ── Ablation ──────────────────────────────────────────────────────────
    # 'full' (MRI + PET + CT + clinical) or 'clinical', 'mri+pet', etc
    ABLATION = 'full'
    ABLATION_PURE_DECISION = True

    # ── MRI / imaging encoders ────────────────────────────────────────────
    # 'pretrained_2p5d', 'snn'
    MRI_ENCODER = 'snn'
    PRETRAINED_2P5D_SLICE_STRIDE = 2
    PRETRAINED_2P5D_UNFREEZE_LAST = False   # frozen backbone: ~220 subjects cannot support fine-tuning it

    # ── Spiking neural network ────────────────────────────────────────────
    T_STEPS          = 2
    LIF_TAU          = 2.0
    LIF_THRESHOLD    = 1.0
    SURROGATE_ALPHA  = 4.0
    SPIKE_PENALTY    = {'mri': 16.0, 'pet': 16.0, 'ct': 4.0}    # chosen on validation, EncoderBenchmarks/README.md
    PET_CT_NORM      = 'gn'       # 'gn' | 'bn'; MRI always uses 'bn'
    SNN_INPUT_CODING = 'direct'   # old SNN3DEncoder only
    ENCODER_CHANNELS = (8, 16, 32)
    ENCODER_DROPOUT  = 0.40
    VIEW_FEAT_DIM    = 32
    SHARE_MRI_ENCODER = True
    SNN_BLOCKS_PER_STAGE = 1      # old SNN3DEncoder only
    FREEZE_ENCODER_EPOCHS = 5

    # ── Separate training of each source ──────────────────────────────────
    IMAGING_STEPS    = 600
    REGION_LOSS      = 1.0
    PET_ROI_COLS     = ('SUVR', 'PIB')
    CT_ROI_COLS      = ('CSF', 'Ventricle')
    REGION_NO_TARGET = ('eTIV', 'PIB')
    # Settings that differ for one source while it trains, e.g. {'pet': {'IMAGING_STEPS': 1200}}.
    # Found with EncoderBenchmarks/run_tune_pet_ct.py.
    SOURCE_SETTINGS  = {'mri': {}, 'pet': {}, 'ct': {}}

    # ── MRI views ─────────────────────────────────────────────────────────
    VIEW_SHAPE = (64, 64, 64)
    MRI_VIEWS  = {
        # 'whole':       (0.00, 1.00, 0.00, 1.00, 0.00, 1.00),
        # 'hippocampus': (0.28, 0.58, 0.32, 0.68, 0.22, 0.78),
        # 'ventricles':  (0.38, 0.72, 0.38, 0.68, 0.38, 0.62),
        'mtl': (0.22, 0.56, 0.28, 0.74, 0.18, 0.82),
        # 'amygdala':    (0.30, 0.55, 0.45, 0.70, 0.25, 0.75),
    }

    # ── Clinical branch ───────────────────────────────────────────────────
    USE_CLINICAL      = True
    CLINICAL_FEAT_DIM = 64
    CLINICAL_LR       = 1e-4
    CLINICAL_MODEL    = 'ensemble'   # 'mlp' | 'ensemble'
    # Others: lgbm, xgb, catboost, svm.
    CLINICAL_ENSEMBLE_MEMBERS = ('rf', 'extratrees')
    CLINICAL_FOREST = {'max_depth': 4, 'min_samples_leaf': 2, 'max_features': 'sqrt'}
    CLINICAL_ENSEMBLE_COMBINE = 'soft_vote'
    CLINICAL_BALANCE_MEMBERS = True  
    CLINICAL_FIT_VISITS = 'all'      
    SCORE_VISITS        = 'all'      

    # ── Dempster-Shafer ───────────────────────────────────────────────────
    EVIDENCE_CAP   = 18.0
    # MRI_* and DECISION_BLEND* below only matter for the jointly trained CLINICAL_MODEL='mlp'.
    MRI_EVIDENCE_CAP = 9.0
    MRI_EVIDENCE_CAP_STANDALONE = 18.0
    CLINICAL_EVIDENCE_CAP_STANDALONE = 18.0
    MRI_EVIDENCE_SCALE = 0.5

    # Soft gate uses CONFLICT_RULE when K > kappa. One of:
    #   'yager', 'ordinal', 'pcr5'
    CONFLICT_RULE  = 'pcr5'
    CONFLICT_KAPPA = 0.20
    CONFLICT_REPORT_KAPPA = 0.20
    CONFLICT_GAMMA = 20.0
    AUX_CLINICAL_ONLY = True
    DECISION_BLEND = 0.15
    DECISION_BLEND_MAX = 0.40
    DECISION_BLEND_KAPPA = 0.20
    DECISION_BLEND_SHARPNESS = 20.0
    
    BRANCH_RELIABILITY = {'mri': 0.80, 'pet': 0.90, 'ct': 0.30, 'clinical': 0.70} # Weigh higher (0<x<1) for more influence

    # ── Loss ──────────────────────────────────────────────────────────────
    LAMBDA_AUX      = 0.8
    LAMBDA_AUX_STANDALONE = 0.8
    LAMBDA_DS       = 0.05
    LAMBDA_K        = 0.30
    LAMBDA_IGN      = 0.05
    LAMBDA_IGN_STANDALONE = 0.0
    LABEL_SMOOTHING = 0.05
    FOCAL_GAMMA     = 2.0
    MCI_LOSS_BOOST  = 1.25
    USE_LOSS_CLASS_WEIGHTS = True

    IGNORANCE_TARGET_CN  = 0.10
    IGNORANCE_TARGET_MCI = 0.15
    IGNORANCE_TARGET_AD  = 0.10

    # ── Training ──────────────────────────────────────────────────────────
    BATCH_SIZE       = 4
    GRAD_ACCUM_STEPS = 1
    NUM_EPOCHS       = 40
    LEARNING_RATE    = 5e-5          # MRI / SNN LR when clinical is also trained
    STANDALONE_IMAGING_LR = 1e-3     # imaging without a jointly-trained clinical branch (benchmark LR)
    IMAGING_HEAD_LR  = 3e-3          # class head of an imaging source (best of 1e-3 to 3e-2 on validation)
    WEIGHT_DECAY     = 1e-3
    MIN_LR           = 1e-6

    CHECKPOINT_WARMUP = 3
    MIN_EPOCHS        = 8
    PATIENCE          = 6
    CKPT_REQUIRE_ALL_CLASSES = True
    CKPT_MAX_OVERFIT_GAP     = 0.35   # reject checkpoints with train_f1 − val_f1 above this
    CKPT_TRAIN_F1_WEIGHT     = 0.0

    # ── Evaluation / output ───────────────────────────────────────────────
    BOOTSTRAP_ROUNDS = 1000
    SELECTIVE_COVERAGE = 0.80
    OUT_DIR = Path("runs")

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Derived values ────────────────────────────────────────────────────
    @property
    def spec(self) -> DatasetSpec:
        if self.DATASET not in self.DATASETS:
            raise KeyError(f"Unknown dataset {self.DATASET!r}; choose from {list(self.DATASETS)}")
        values = dict(self.DATASETS[self.DATASET])
        if self.TRAIN_VISITS:
            values['train_visits'] = self.TRAIN_VISITS
        if values['train_visits'] not in ('last', 'all'):
            raise ValueError(f"train_visits must be 'last' or 'all', got {values['train_visits']!r}")
        cols, extra = tuple(values['clinical_cols']), self.LEAK_FEATURES
        extra = (extra,) if isinstance(extra, str) else tuple(extra)   # ('MMSE') is a plain string
        values['clinical_cols'] = cols + tuple(f for f in extra if f not in cols)
        return DatasetSpec(name=self.DATASET, **values)

    @property
    def CLINICAL_COLS(self) -> Tuple[str, ...]:
        return self.spec.clinical_cols

    @property
    def MRI_ROI_COLS(self) -> Tuple[str, ...]:
        return self.spec.mri_roi_cols

    def roi_cols(self, source: str) -> Tuple[str, ...]:
        return {'mri': self.MRI_ROI_COLS, 'pet': self.PET_ROI_COLS, 'ct': self.CT_ROI_COLS}[source]

    @property
    def MRI_PROCESSED_DIR(self) -> Path:
        return self.spec.root / self.PROCESSED_SUBDIR

    def mri_in_channels(self) -> int:
        return 2 if self.MRI_USE_GM_CHANNEL else 1

    def active_sources(self) -> FrozenSet[str]:
        sources = parse_ablation(self.ABLATION)
        if not self.USE_CLINICAL:
            sources = sources - {'clinical'}
        return sources

    def uses(self, source: str) -> bool:
        return source in self.active_sources()

    def clinical_is_ensemble(self) -> bool:
        model = str(self.CLINICAL_MODEL or 'mlp').strip().lower()
        if model not in ('mlp', 'ensemble'):
            raise ValueError(f"CLINICAL_MODEL must be 'mlp' or 'ensemble', got {self.CLINICAL_MODEL!r}")
        return model == 'ensemble' and 'clinical' in self.active_sources()

    def snapshot(self) -> dict:
        """JSON-friendly copy of every setting, for run provenance."""
        names = [n for n in dir(self) if n.isupper()] + ['CLINICAL_COLS', 'MRI_ROI_COLS', 'MRI_PROCESSED_DIR']
        out = {n: getattr(self, n) for n in names}
        out['spec'] = self.spec.__dict__
        return out

def parse_ablation(value: str) -> FrozenSet[str]:
    """``full`` or a plus/comma-separated subset of ``mri``, ``pet``, ``ct``, ``clinical``."""
    raw = str(value or '').strip().lower()
    if raw == 'full':
        return frozenset(ABLATION_SOURCES)
    parts = []
    for token in raw.replace(',', '+').split('+'):
        token = token.strip()
        if not token:
            continue
        if token not in ABLATION_SOURCES:
            raise ValueError(
                f"Unknown ablation source {token!r}. Use 'full' or a plus-separated "
                f"subset of {', '.join(ABLATION_SOURCES)}.")
        parts.append(token)
    if not parts:
        raise ValueError("Ablation is empty.")
    return frozenset(parts)

cfg = Config()
