"""Shared infrastructure for the MRI-only encoder-architecture benchmarks in ``EncoderBenchmarks/``.

Loads whichever OASIS-3 sessions are currently preprocessed, crops every subject's
MRI to the same 64^3 MTL view the production SNN sees, and runs a plain weighted/label-smoothed
cross-entropy classification loop -- no Dempster-Shafer theory, no clinical/PET/CT branches -- so
the three encoder-architecture comparisons aren't entangled with the fusion pipeline.

Nothing here is imported by, or modifies, the production modules; it only reads a few of their
helper functions (dataset loading, MRI view cropping, augmentation, metrics).
"""
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import cfg
from MODULE.DataModule import (Sequences, Visit, augment_mri, load_mri_tensor, make_stratified_folds,
                                processed_tensor_path, set_seed, split_sequences)
from MODULE.FusionModule import extract_view
from MODULE.MetricsModule import Predictions, compute_metrics, macro_f1
from Oasis3Module import load_sequences as _load_oasis3_sequences

log = logging.getLogger("EncoderBenchmarks")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format='%(levelname)s | %(message)s')

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Match ExperimentModule's imaging-only schedule: lighter dropout than the fusion default (0.40).
IMAGING_DROPOUT = 0.10


# ──────────────────────────────────────────────────────────────
# Data: MRI-only, whatever is actually preprocessed on disk
# ──────────────────────────────────────────────────────────────

def load_mri_only_sequences() -> Sequences:
    """All OASIS-3 visits with a usable CDR and a *processed* MRI tensor on disk.

    Uses whatever ``cfg.spec`` / ``cfg.DATASET`` currently point at (OASIS-3 by default). Batch-2
    sessions are picked up automatically the moment ``OtherModules.mri_preprocess`` has produced
    their tensors -- no code changes needed here.
    """
    sequences = _load_oasis3_sequences(cfg.spec)
    filtered: Sequences = []
    dropped = 0
    for seq in sequences:
        visits = [v for v in seq if processed_tensor_path(str(v['mri_id'])).exists()]
        dropped += len(seq) - len(visits)
        if visits:
            filtered.append(visits)
    if dropped:
        log.info(f"  Dropped {dropped} visit(s) without a processed MRI tensor.")
    if not filtered:
        raise RuntimeError(
            "No OASIS-3 subject has a processed MRI tensor yet. Run "
            "`python -m OtherModules.mri_preprocess` first.")
    return filtered


# ──────────────────────────────────────────────────────────────
# Dataset: single 64^3 MTL-view crop per visit, MRI-only
# ──────────────────────────────────────────────────────────────

class MRIOnlyDataset(Dataset):
    """One sample per visit (``visits='last'``: final visit only), MRI-only, no clinical/PET/CT."""

    def __init__(self, sequences: Sequences, visits: str = 'last', augment: bool = False):
        assert visits in ('last', 'all'), visits
        self.augment = augment
        self.box = cfg.MRI_VIEWS['mtl']
        self.out_shape = cfg.VIEW_SHAPE
        self.samples: List[Visit] = [seq[-1] for seq in sequences] if visits == 'last' \
            else [v for seq in sequences for v in seq]

    def __len__(self) -> int:
        return len(self.samples)

    def _view(self, visit: Visit) -> Tensor:
        mri = load_mri_tensor(visit)                                      # (C, D, H, W)
        if self.augment:
            mri = augment_mri(mri)
        view = extract_view(mri.unsqueeze(0), self.box, self.out_shape)   # (1, C, d, h, w)
        return view.squeeze(0)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        visit = self.samples[idx]
        return {'mri_view': self._view(visit), 'label': torch.tensor(int(visit['label']), dtype=torch.long)}

    def labels(self) -> List[int]:
        return [int(v['label']) for v in self.samples]

    def label_counts(self, num_classes: int = cfg.NUM_CLASSES) -> List[int]:
        counts = [0] * num_classes
        for label in self.labels():
            counts[label] += 1
        return counts


def inverse_frequency(counts: List[int]) -> Tensor:
    total = sum(counts)
    return torch.tensor([total / (cfg.NUM_CLASSES * max(c, 1)) for c in counts], dtype=torch.float32)


def make_loaders(data: Dict[str, Sequences], batch_size: int, num_workers: int = 0):
    """Train (augmented, class-balanced) / val / test (last-visit, no augmentation) loaders."""
    train_ds = MRIOnlyDataset(data['train'], visits='last', augment=True)
    val_ds = MRIOnlyDataset(data['val'], visits='last', augment=False)
    test_ds = MRIOnlyDataset(data['test'], visits='last', augment=False)
    counts = train_ds.label_counts()
    inv_freq = inverse_frequency(counts)
    labels = train_ds.labels()
    sampler = WeightedRandomSampler([inv_freq[y].item() for y in labels], num_samples=len(train_ds),
                                    replacement=True)
    common_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    lone_tail = len(train_ds) > batch_size and len(train_ds) % batch_size == 1
    train_loader = DataLoader(train_ds, sampler=sampler, drop_last=lone_tail, **common_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **common_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **common_kwargs)
    return train_loader, val_loader, test_loader, counts


# ──────────────────────────────────────────────────────────────
# Model: encoder + linear head (mirrors FusionModule's imaging-only aux head)
# ──────────────────────────────────────────────────────────────

class EncoderClassifier(nn.Module):
    """``encoder(mri_view) -> (B, out_dim)`` followed by LayerNorm/Dropout/Linear(out_dim, n_classes).

    Works for any encoder whose ``forward`` returns a ``(B, out_dim)`` feature vector -- the same
    contract ``MODULE.SNNModule.SNN3DEncoder`` already follows, so all three benchmarked encoders
    plug into this one head.
    """

    def __init__(self, encoder: nn.Module, out_dim: int = cfg.VIEW_FEAT_DIM, n_classes: int = cfg.NUM_CLASSES,
                 dropout: float = IMAGING_DROPOUT):
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, n_classes)

    def forward(self, mri_view: Tensor) -> Tensor:
        feat = self.encoder(mri_view)
        return self.head(self.dropout(self.norm(feat)))


# ──────────────────────────────────────────────────────────────
# Train / eval loop (plain weighted + label-smoothed cross-entropy, no DS theory)
# ──────────────────────────────────────────────────────────────

@dataclass
class FoldResult:
    fold: int
    val_acc: float
    val_macro_f1: float
    test_metrics: Dict
    epoch_seconds: float


def _epoch(model: nn.Module, loader: DataLoader, device: torch.device, loss_fn, optimizer=None) -> Dict:
    train = optimizer is not None
    model.train(train)
    total, n, correct = 0.0, 0, 0
    labels_all, preds_all = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            mri = batch['mri_view'].to(device)
            labels = batch['label'].to(device)
            logits = model(mri)
            loss = loss_fn(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += float(loss.item()) * labels.shape[0]
            n += labels.shape[0]
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            labels_all.append(labels.detach().cpu().numpy())
            preds_all.append(preds.detach().cpu().numpy())
    labels_np, preds_np = np.concatenate(labels_all), np.concatenate(preds_all)
    pred_counts = [int((preds_np == c).sum()) for c in range(cfg.NUM_CLASSES)]
    return {'loss': total / max(n, 1), 'acc': correct / max(n, 1), 'f1': macro_f1(labels_np, preds_np),
            'pred_counts': pred_counts}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> Predictions:
    model.eval()
    labels_all, probs_all = [], []
    for batch in loader:
        mri = batch['mri_view'].to(device)
        labels = batch['label']
        probs = F.softmax(model(mri), dim=1)
        labels_all.append(labels.numpy())
        probs_all.append(probs.detach().cpu().numpy())
    labels_np = np.concatenate(labels_all)
    probs_np = np.concatenate(probs_all)
    n = len(labels_np)
    zeros = np.zeros(n)
    return Predictions(labels=labels_np, probs=probs_np, uncertainty=zeros, K=zeros, gate=zeros, blend=zeros,
                       conflict_flag=np.zeros(n, dtype=bool))


def train_and_eval_fold(build_model_fn: Callable[[], nn.Module], data: Dict[str, Sequences], device: torch.device,
                        epochs: int, batch_size: int, lr: float, weight_decay: float = 1e-3,
                        label_smoothing: float = 0.05, patience: int = 12, min_epochs: int = 8,
                        num_workers: int = 0, return_model: bool = False):
    """Trains ``build_model_fn()`` on ``data['train']``, selects by val macro-F1, reports test
    metrics via ``MODULE.MetricsModule.compute_metrics``. Pass ``return_model=True`` to also get
    the trained (best-checkpoint) model back, e.g. for the rate-coding conversion benchmark.

    Class balance is handled only by the ``WeightedRandomSampler`` in ``make_loaders`` — do **not**
    also pass inverse-frequency loss weights (that double-correction collapsed MRI-only runs to
    always-predict-AD). Matches ``ExperimentModule``'s imaging-only schedule (no loss class weights).
    """
    train_loader, val_loader, test_loader, counts = make_loaders(data, batch_size, num_workers)
    log.info(f"    train class counts {counts} (sampler balances; loss is unweighted CE)")
    # Sampler already rebalances; unweighted CE avoids the minority-class collapse seen when both
    # WeightedRandomSampler and inverse-frequency CE weights were applied together.
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    model = build_model_fn().to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr / 50)

    best_f1, best_acc, best_state, epochs_since_best, epoch = -1.0, 0.0, None, 0, 0
    t0 = time.time()
    for epoch in range(epochs):
        train_metrics = _epoch(model, train_loader, device, loss_fn, optimizer)
        scheduler.step()
        val_metrics = _epoch(model, val_loader, device, loss_fn)
        log.info(f"    epoch {epoch + 1:02d}/{epochs} | train loss={train_metrics['loss']:.3f} "
                 f"f1={train_metrics['f1']:.3f} | val loss={val_metrics['loss']:.3f} "
                 f"f1={val_metrics['f1']:.3f} | val_pred_counts={val_metrics['pred_counts']}")
        improved = val_metrics['f1'] > best_f1
        if improved:
            best_f1, best_acc = val_metrics['f1'], val_metrics['acc']
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
        if epoch + 1 >= min_epochs and epochs_since_best >= patience:
            log.info(f"    early stop at epoch {epoch + 1}")
            break
    epoch_seconds = (time.time() - t0) / max(epoch + 1, 1)
    if best_state is not None:
        model.load_state_dict(best_state)
    preds = predict(model, test_loader, device)
    test_metrics = compute_metrics(preds)
    pred_counts = [int((preds.preds == c).sum()) for c in range(cfg.NUM_CLASSES)]
    log.info(f"    test pred_counts={pred_counts} (collapse if one class dominates)")
    result = FoldResult(fold=-1, val_acc=best_acc, val_macro_f1=best_f1, test_metrics=test_metrics,
                        epoch_seconds=epoch_seconds)
    return (result, model) if return_model else result


# ──────────────────────────────────────────────────────────────
# CV driver + reporting
# ──────────────────────────────────────────────────────────────

def run_cv(name: str, build_model_fn: Callable[[], nn.Module], sequences: Sequences, device: torch.device,
          folds: int = 5, epochs: int = 40, batch_size: int = 8, lr: float = 3e-4, seed: int = 42,
          num_workers: int = 0) -> Dict:
    """Subject-level stratified k-fold CV over ``sequences``, training/evaluating one fold at a
    time with ``train_and_eval_fold``. Writes ``summary.json`` and returns the summary dict."""
    set_seed(seed)
    fold_defs = make_stratified_folds(sequences, n_folds=folds, seed=seed)
    results: List[FoldResult] = []
    for i, idx in enumerate(fold_defs):
        log.info(f"  [{name}] fold {i + 1}/{folds}")
        data = split_sequences(sequences, idx)
        result = train_and_eval_fold(build_model_fn, data, device, epochs=epochs, batch_size=batch_size, lr=lr,
                                     num_workers=num_workers)
        result.fold = i
        results.append(result)
        log.info(f"  [{name}] fold {i + 1} | val_f1={result.val_macro_f1:.4f} "
                 f"test_acc={result.test_metrics['acc']:.4f} test_f1={result.test_metrics['macro_f1']:.4f}")
    summary = summarize(name, results)
    save_results(name, summary)
    return summary


_SUMMARY_KEYS = ('acc', 'macro_f1', 'bal_acc', 'auroc', 'brier', 'ece')


def summarize(name: str, results: List[FoldResult]) -> Dict:
    def agg(key: str) -> Dict[str, float]:
        values = np.array([r.test_metrics[key] for r in results], dtype=np.float64)
        return {'mean': float(values.mean()), 'std': float(values.std(ddof=1)) if len(values) > 1 else 0.0}

    return {
        'name': name,
        'n_folds': len(results),
        'per_fold': [{'fold': r.fold, 'val_acc': r.val_acc, 'val_macro_f1': r.val_macro_f1,
                      'epoch_seconds': r.epoch_seconds,
                      **{f'test_{k}': r.test_metrics[k] for k in _SUMMARY_KEYS}}
                     for r in results],
        'summary': {k: agg(k) for k in _SUMMARY_KEYS},
        'mean_epoch_seconds': float(np.mean([r.epoch_seconds for r in results])) if results else 0.0,
    }


def save_results(name: str, summary: Dict) -> Path:
    out_dir = RESULTS_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    log.info(f"  Results written to {out_dir / 'summary.json'}")
    return out_dir


def print_comparison(rows: List[Dict]) -> None:
    """``rows`` is a list of per-model summaries from ``run_cv``; prints a side-by-side table."""
    header = f"{'model':<28}" + "".join(f"{k:>12}" for k in _SUMMARY_KEYS) + f"{'sec/epoch':>12}"
    log.info(header)
    for row in rows:
        s = row['summary']
        cells = "".join(f"{s[k]['mean']:>12.4f}" for k in _SUMMARY_KEYS)
        log.info(f"{row['name']:<28}{cells}{row['mean_epoch_seconds']:>12.2f}")
