"""Subject-level (repeated) cross-validation experiments.

For every fold: normalise on train subjects, train with validation early stopping, test the
selected checkpoint once. The RF / LR baselines run on the *same* folds, so the report includes
paired comparisons and bootstrap confidence intervals on pooled out-of-fold predictions.

Each run writes ``<OUT_DIR>/<dataset>_<ablation>_<timestamp>/``:
    config.json            every setting used
    fold<R>_<F>_*.{pt,json} checkpoint and metrics per fold
    oof_predictions.csv    one row per (repeat, subject): label, prediction, probabilities
    summary.json           per-fold results, summary statistics, baseline comparison
    run.log                the full log
"""
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import ABLATION_SOURCES, cfg
from MODULE.DataModule import (CrossSectionalWrapper, Sequences, SubjectDataset, load_dataset, longitudinal_collate_fn,
                        make_holdout_split, make_stratified_folds, set_seed, split_sequences, subject_labels)
from MODULE.FusionModule import DSSNMMF
from MODULE.ClinicalEnsemble import ensemble_ckpt_path
from MODULE.LongitudinalModule import subject_final_labels
from MODULE.MetricsModule import Predictions, compute_metrics, macro_f1
from MODULE.RegionModule import attach_regions
from OtherModules.baselines import run_baselines
from MODULE.TrainerModule import Trainer, evaluate_longitudinal

log = logging.getLogger("DS-SNN")
_SUMMARY_KEYS = [
    ('test_acc', 'Test accuracy'), ('test_macro_f1', 'Test macro-F1'), ('test_bal_acc', 'Test balanced accuracy'),
    ('test_auroc', 'Test macro AUROC'), ('test_brier', 'Test Brier'), ('test_ece', 'Test ECE'),
    ('test_sel_acc_unc', 'Selective acc (Pl−Bel)'), ('test_sel_acc_conf', 'Selective acc (max prob)'),
    ('test_mean_K', 'Test meanK'), ('test_conflict_rate', 'Test high-conflict rate'),
    ('test_mean_gate', 'Test mean soft-gate'), ('test_mean_decision_blend', 'Test mean decision blend'),
    ('longitudinal_acc', 'Longitudinal (last-visit)'), ('longitudinal_acc_dempster', 'Longitudinal (Dempster)'),
    ('val_acc', 'Val accuracy (selected)'), ('val_macro_f1', 'Val macro-F1 (selected)'),
]


# ──────────────────────────────────────────────────────────────
# One train/val/test split
# ──────────────────────────────────────────────────────────────

def _inverse_frequency(counts: List[int]) -> torch.Tensor:
    total = sum(counts)
    return torch.tensor([total / (cfg.NUM_CLASSES * max(c, 1)) for c in counts], dtype=torch.float32)


def build_loaders(data: Dict[str, Sequences]):
    """Returns (train, val, test, test-longitudinal loaders, loss class weights, train class counts).

    ``train_visits='last'``: cross-sectional — one last-visit sample per subject for train/val/test;
    ``evaluate_longitudinal`` runs separately on a full-sequence test loader as a secondary diagnostic.
    ``train_visits='all'``: sequence-consistent — train/val/test all use ``SubjectDataset`` +
    ``longitudinal_collate_fn`` (``forward_sequence`` / ``TemporalAccumulator``), so checkpoint
    selection and the primary test metrics are produced the same way training is. The secondary
    ``evaluate_longitudinal`` diagnostic is skipped in this mode (would be redundant with ``test_*``).
    """
    sequence_train = cfg.spec.train_visits == 'all'
    if sequence_train:
        train_ds = SubjectDataset(data['train'], augment=True)
        labels = subject_final_labels(data['train'])
        counts = [labels.count(c) for c in range(cfg.NUM_CLASSES)]
        seq_kwargs = dict(collate_fn=longitudinal_collate_fn)
    else:
        train_ds = CrossSectionalWrapper(data['train'], visits='last', augment=True)
        labels = train_ds.labels()
        counts = train_ds.label_counts()
        seq_kwargs = {}

    inv_freq = _inverse_frequency(counts)
    mode = 'sequence' if sequence_train else 'last'
    log.info(f"  Train samples: {len(train_ds)} ({mode}) | class counts {counts} "
             f"→ sampler weights {[round(w, 3) for w in inv_freq.tolist()]}")

    common = dict(batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS, pin_memory=torch.cuda.is_available())
    sampler = WeightedRandomSampler([inv_freq[y].item() for y in labels],
                                    num_samples=len(train_ds), replacement=True)
    lone_tail = len(train_ds) > cfg.BATCH_SIZE and len(train_ds) % cfg.BATCH_SIZE == 1  # BatchNorm needs >1 sample

    if sequence_train:
        val_loader = DataLoader(SubjectDataset(data['val']), shuffle=False, collate_fn=longitudinal_collate_fn,
                                **common)
        test_loader = DataLoader(SubjectDataset(data['test']), shuffle=False, collate_fn=longitudinal_collate_fn,
                                 **common)
        long_loader = None  # redundant: test_loader is already sequence-based.
    else:
        val_loader = DataLoader(CrossSectionalWrapper(data['val']), shuffle=False, **common)
        test_loader = DataLoader(CrossSectionalWrapper(data['test']), shuffle=False, **common)
        long_loader = DataLoader(SubjectDataset(data['test']), shuffle=False, collate_fn=longitudinal_collate_fn,
                                 batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS)

    loaders = (
        DataLoader(train_ds, sampler=sampler, drop_last=lone_tail, **common, **seq_kwargs),
        val_loader,
        test_loader,
        long_loader,
    )
    if cfg.USE_LOSS_CLASS_WEIGHTS:
        weights = inv_freq.clone()
        weights[1] *= cfg.MCI_LOSS_BOOST
    else:
        weights = torch.ones(cfg.NUM_CLASSES)
    return (*loaders, weights, counts)


def _clinical_xy(sequences: Sequences, visits: str) -> Tuple[np.ndarray, np.ndarray]:
    """Scaled clinical rows and labels for the train fold (``visits`` is ``last`` or ``all``)."""
    rows, labels = [], []
    for seq in sequences:
        chosen = seq if visits == 'all' else [seq[-1]]
        for visit in chosen:
            rows.append(np.asarray(visit['clinical'], dtype=np.float64))
            labels.append(int(visit['label']))
    return np.stack(rows), np.asarray(labels, dtype=np.int64)


def run_split(data: Dict[str, Sequences], device: torch.device, ckpt_path: str) -> Tuple[dict, Predictions]:
    """Train on ``data['train']``, select on val, evaluate once on test."""
    # Also applies with the frozen clinical ensemble: imaging is then the only part being trained.
    imaging_only = any(cfg.uses(s) for s in ('mri', 'pet', 'ct')) and \
        (not cfg.uses('clinical') or cfg.clinical_is_ensemble())
    saved = {k: getattr(cfg, k) for k in ('ABLATION', 'FOCAL_GAMMA', 'USE_LOSS_CLASS_WEIGHTS', 'NUM_EPOCHS')}
    if imaging_only:
        cfg.FOCAL_GAMMA, cfg.USE_LOSS_CLASS_WEIGHTS = 1.0, False
        log.info(f"  Imaging schedule: lr={cfg.STANDALONE_IMAGING_LR} dropout={cfg.ENCODER_DROPOUT} "
                 f"focal_gamma=1.0 loss_class_weights=False | {cfg.IMAGING_STEPS} steps, last weights kept")
    try:
        return _run_split(data, device, ckpt_path)
    finally:
        for key, value in saved.items():
            setattr(cfg, key, value)


def _train_each_source(model: DSSNMMF, data: Dict[str, Sequences], device: torch.device, ckpt_path: str) -> Dict[str, dict]:
    """Train every source alone, exactly as its single-source ablation does, and copy it into ``model``.
    Returns each source's own test scores, so a source that stops working shows up in the report."""
    ablation, epochs, seed, alone = cfg.ABLATION, cfg.NUM_EPOCHS, torch.initial_seed(), {}
    for source in [s for s in ABLATION_SOURCES if cfg.uses(s)]:
        log.info(f"\n  ── {source.upper()} on its own ──")
        path = str(Path(ckpt_path).with_suffix('')) + f'.{source}.pt'
        cfg.ABLATION = source
        set_seed(seed)          # same start in every run, so MRI is the same model in 'mri' and in 'full'
        try:
            result, _ = _run_split({k: _drop_unscanned(v) for k, v in data.items()}, device, path)
        finally:
            cfg.ABLATION, cfg.NUM_EPOCHS = ablation, epochs
        if source == 'clinical':
            model.clinical_encoder.load(ensemble_ckpt_path(path))
        else:
            unexpected = model.load_state_dict(torch.load(path, map_location='cpu'), strict=False).unexpected_keys
            assert not unexpected, unexpected
        alone[source] = {k: result[f'test_{k}'] for k in ('acc', 'macro_f1', 'auroc')}
    model.requires_grad_(False)
    return alone


def _run_split(data: Dict[str, Sequences], device: torch.device, ckpt_path: str) -> Tuple[dict, Predictions]:
    """One split, with ``cfg.SOURCE_SETTINGS`` applied while a single source trains."""
    sources = cfg.active_sources()
    own = cfg.SOURCE_SETTINGS.get(next(iter(sources)), {}) if len(sources) == 1 else {}
    saved = {key: getattr(cfg, key) for key in own}         # fails on a misspelt setting
    try:
        for key, value in own.items():
            setattr(cfg, key, value)
        if own:
            log.info(f"  Settings of this source: {own}")
        return _fit_and_test(data, device, ckpt_path)
    finally:
        for key, value in saved.items():
            setattr(cfg, key, value)


def _fit_and_test(data: Dict[str, Sequences], device: torch.device, ckpt_path: str) -> Tuple[dict, Predictions]:
    train_loader, val_loader, test_loader, long_loader, weights, counts = build_loaders(data)
    model = DSSNMMF()
    imaging, alone = model.use_mri or model.use_pet or model.use_ct, {}
    one_by_one = model.separate and imaging                 # else: clinical only, or the jointly trained MLP
    if one_by_one and len(model.sources) > 1:
        alone = _train_each_source(model, data, device, ckpt_path)
        log.info(f"\n  ── Fusion of {sorted(model.sources)} (nothing left to train) ──")
    elif one_by_one:
        cfg.NUM_EPOCHS = min(cfg.NUM_EPOCHS, -(-cfg.IMAGING_STEPS // max(len(train_loader), 1)))
    elif model.uses_ensemble:
        X, y = _clinical_xy(data['train'], 'last' if cfg.spec.train_visits == 'last' else cfg.CLINICAL_FIT_VISITS)
        model.clinical_encoder.fit(X, y)
    trainer = Trainer(model.to(device), device=device, class_weights=weights)
    trainer.fit(train_loader, val_loader, save_path=ckpt_path, keep_last=one_by_one)
    trainer.load_checkpoint(ckpt_path)

    preds = trainer.predict(test_loader)
    metrics = compute_metrics(preds)
    trainer._log_confusion(metrics['confusion'])
    if long_loader is not None:
        longitudinal = evaluate_longitudinal(trainer.eval_model, long_loader, device=device)
    else:
        # Sequence mode: test_loader is already full-sequence, so test_* already *is* the
        # longitudinal number produced by forward_sequence. Keep the schema stable without a
        # redundant second forward pass over every test subject.
        longitudinal = {'longitudinal_acc': metrics['acc'], 'longitudinal_acc_dempster': metrics['acc']}

    result = {'train_counts': counts, 'val_acc': trainer.best_val_acc, 'val_macro_f1': trainer.best_val_f1,
              'val_score': trainer.best_score, 'confusion': metrics['confusion'].tolist(), **longitudinal}
    result.update({f'test_{k}': v for k, v in metrics.items() if k != 'confusion'})
    result['test_firing_rate'] = trainer.firing_rates
    result['sources_alone'] = alone
    if trainer.firing_rates:
        log.info("  Test firing rate | " + "  ".join(f"{s.upper()} {r:.1%}" for s, r in trainer.firing_rates.items()))
    log.info(f"\n  Test | acc={result['test_acc']:.4f} macroF1={result['test_macro_f1']:.4f} "
             f"bal_acc={result['test_bal_acc']:.4f} auroc={result['test_auroc']:.3f} ece={result['test_ece']:.3f} "
             f"per_class_f1={[f'{f:.2f}' for f in result['test_per_class_f1']]} meanK={result['test_mean_K']:.3f} "
             f"hi-rate={result['test_conflict_rate']:.2f} gate={result['test_mean_gate']:.2f} "
             f"blend={result['test_mean_decision_blend']:.2f}")
    log.info(f"  Longitudinal last-visit {longitudinal['longitudinal_acc']:.4f} | "
             f"equal-Dempster {longitudinal['longitudinal_acc_dempster']:.4f}")
    return result, preds


# ──────────────────────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────────────────────

def _mean_std(values) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {'mean': float(np.nanmean(arr)), 'std': float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
            'values': arr.tolist()}


def summarise(results: List[dict]) -> dict:
    summary = {key: _mean_std([r[key] for r in results]) for key, _ in _SUMMARY_KEYS}
    per_class = np.array([r['test_per_class_f1'] for r in results])
    summary['test_per_class_f1'] = {name: _mean_std(per_class[:, i]) for i, name in enumerate(cfg.CLASSES)}
    return summary


def bootstrap_comparison(labels: np.ndarray, oof: Dict[str, np.ndarray], reference: str,
                         rounds: int, seed: int) -> Dict[str, dict]:
    """Bootstrap subjects; each draw averages macro-F1 over repeats.

    ``oof[name]`` is (repeats, N) predictions (-1 = not tested). Returns, per method, the
    pooled macro-F1 with a 95% CI and, for methods other than ``reference``, the paired
    difference ``reference − method`` with the share of draws where it is ≤ 0.
    """
    covered = np.where((oof[reference] >= 0).all(axis=0))[0]
    draws = np.random.default_rng(seed).integers(0, len(covered), size=(rounds, len(covered)))

    def pooled(preds: np.ndarray, idx: np.ndarray) -> float:
        return float(np.mean([macro_f1(labels[idx], p[idx]) for p in preds]))

    boot = {name: np.array([pooled(p, covered[d]) for d in draws]) for name, p in oof.items()}
    out = {}
    for name, p in oof.items():
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        out[name] = {'macro_f1': pooled(p, covered), 'ci95': [float(lo), float(hi)]}
        if name != reference:
            diff = boot[reference] - boot[name]
            dlo, dhi = np.percentile(diff, [2.5, 97.5])
            out[name].update(delta_vs_reference=pooled(oof[reference], covered) - out[name]['macro_f1'],
                             delta_ci95=[float(dlo), float(dhi)], frac_delta_le_zero=float((diff <= 0).mean()))
    return out


# ──────────────────────────────────────────────────────────────
# Reporting
# ──────────────────────────────────────────────────────────────

def _fmt(values) -> str:
    return str([f'{v:.3f}' for v in values])


def log_summary(summary: dict, n_units: int, baselines: dict, pooled: Optional[dict]) -> None:
    bar = "=" * 76
    log.info(f"\n{bar}\nSUBJECT-LEVEL CV SUMMARY — {n_units} fold(s)  (mean ± std)\n{bar}")
    for key, name in _SUMMARY_KEYS:
        s = summary[key]
        log.info(f"  {name:<28} {s['mean']:.4f} ± {s['std']:.4f}   {_fmt(s['values'])}")
    log.info("  Per-class F1 (test):")
    for name, s in summary['test_per_class_f1'].items():
        log.info(f"    {name:<6} {s['mean']:.4f} ± {s['std']:.4f}   {_fmt(s['values'])}")

    log.info("-" * 76 + "\n  Baselines on identical folds, inputs: "
             + ("clinical only" if cfg.active_sources() == {'clinical'} else "clinical + FreeSurfer volumes")
             + " (macro-F1 mean ± std; paired fold Δ = model − baseline)")
    model_f1 = np.array(summary['test_macro_f1']['values'])
    for name, folds in baselines.items():
        f1 = np.array([f['macro_f1'] for f in folds])
        log.info(f"    {name:<8} {f1.mean():.4f} ± {(f1.std(ddof=1) if len(f1) > 1 else 0.0):.4f}   "
                 f"Δ={float((model_f1 - f1).mean()):+.4f}   model ≥ baseline in "
                 f"{int((model_f1 >= f1).sum())}/{len(f1)} folds")
    if pooled:
        log.info("-" * 76 + "\n  Pooled out-of-fold macro-F1, bootstrap 95% CI over subjects")
        for name, p in pooled.items():
            extra = (f"   Δ(model−{name})={p['delta_vs_reference']:+.4f} CI [{p['delta_ci95'][0]:+.3f}, "
                     f"{p['delta_ci95'][1]:+.3f}]  P(Δ≤0)={p['frac_delta_le_zero']:.3f}"
                     if 'delta_vs_reference' in p else "")
            log.info(f"    {name:<8} {p['macro_f1']:.4f}  [{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}]{extra}")
    log.info(bar)
    log.info("Report test metrics only; validation numbers are for early stopping. "
             "Tune hyperparameters on validation, never on these test folds.")


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default))


# ──────────────────────────────────────────────────────────────
# Experiment driver
# ──────────────────────────────────────────────────────────────

def _plan_folds(sequences: Sequences) -> List[List[Dict[str, np.ndarray]]]:
    """Per repeat, a list of train/val/test index dicts (a single holdout when USE_CV is off)."""
    if not cfg.USE_CV:
        return [[make_holdout_split(sequences, seed=cfg.SPLIT_SEED)]]
    return [make_stratified_folds(sequences, cfg.N_FOLDS, cfg.SPLIT_SEED + r, cfg.CV_VAL_FRAC)
            for r in range(cfg.REPEATS)]


def _drop_unscanned(sequences: Sequences) -> Sequences:
    """PET-/CT-only runs: drop visits (and subjects) without an active scan, which would otherwise
    be scored on a constant prediction."""
    if cfg.uses('mri') or cfg.uses('clinical'):
        return sequences
    keys = [f'{s}_id' for s in ('pet', 'ct') if cfg.uses(s)]
    kept = [[v for v in seq if any(v.get(k) for k in keys)] for seq in sequences]
    return [seq for seq in kept if seq]


def run_experiment(device: torch.device, sequences: Optional[Sequences] = None,
                   run_dir: Optional[Path] = None) -> dict:
    sequences = attach_regions(_drop_unscanned(sequences if sequences is not None else load_dataset()))
    labels = subject_labels(sequences)
    log.info(f"Dataset {cfg.DATASET}: {len(sequences)} subjects | final-label counts {cfg.CLASSES} = "
             f"{[int((labels == c).sum()) for c in range(cfg.NUM_CLASSES)]}")

    leaked = [f for f in cfg.CLINICAL_COLS if f in ('CDR', 'MMSE')]
    leak = f"_leak-{'-'.join(leaked)}" if leaked else ''
    if leaked:
        log.warning(f"LEAKY CONTRAST RUN: {leaked} are clinical inputs; do not report as primary results.")
    run_dir = Path(run_dir or cfg.OUT_DIR / f"{cfg.DATASET}_{cfg.ABLATION}{leak}_{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run_dir / 'run.log', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(levelname)s | %(message)s'))
    log.addHandler(handler)
    try:
        _dump(run_dir / 'config.json', cfg.snapshot())
        folds_by_repeat = _plan_folds(sequences)
        n_rep, n_subj = len(folds_by_repeat), len(sequences)
        oof = {'model': np.full((n_rep, n_subj), -1, dtype=np.int64)}
        baseline_folds: Dict[str, List[dict]] = {}
        rows, results = [], []

        for r, folds in enumerate(folds_by_repeat):
            baselines = run_baselines(sequences, folds)
            for name, res in baselines.items():
                baseline_folds.setdefault(name, []).extend(res['folds'])
                oof.setdefault(name, np.full((n_rep, n_subj), -1, dtype=np.int64))[r] = res['oof']

            for f, indices in enumerate(folds):
                tag = f"r{r + 1}f{f + 1}"
                log.info(f"\n{'#' * 76}\n# REPEAT {r + 1}/{n_rep}  FOLD {f + 1}/{len(folds)}  "
                         f"train={len(indices['train'])} val={len(indices['val'])} test={len(indices['test'])}\n{'#' * 76}")
                set_seed(cfg.SEED + f + 100 * r)
                result, preds = run_split(split_sequences(sequences, indices), device,
                                          str(run_dir / f"fold_{tag}_best.pt"))
                result.update(repeat=r + 1, fold=f + 1)
                results.append(result)
                _dump(run_dir / f"fold_{tag}_metrics.json", result)

                oof['model'][r, indices['test']] = preds.preds
                for j, subj in enumerate(indices['test']):
                    rows.append({'repeat': r + 1, 'fold': f + 1, 'subject_idx': int(subj),
                                 'subject_id': sequences[subj][-1]['subject_id'], 'label': int(preds.labels[j]),
                                 'pred': int(preds.preds[j]), 'uncertainty': float(preds.uncertainty[j]),
                                 'K': float(preds.K[j]),
                                 **{f'p_{cfg.CLASSES[c]}': float(preds.probs[j, c]) for c in range(cfg.NUM_CLASSES)},
                                 **{f'pred_{n}': int(res['oof'][subj]) for n, res in baselines.items()}})

        pd.DataFrame(rows).to_csv(run_dir / 'oof_predictions.csv', index=False)
        summary = summarise(results)
        pooled = bootstrap_comparison(labels, oof, 'model', cfg.BOOTSTRAP_ROUNDS, cfg.SEED) if cfg.USE_CV else None
        log_summary(summary, len(results), baseline_folds, pooled)
        if results[0]['sources_alone']:
            log.info("  Each source on its own, test (mean over folds; PET / CT: subjects with that scan only)")
            for s in results[0]['sources_alone']:
                log.info(f"    {s:<9} " + "  ".join(
                    f"{m} {np.nanmean([r['sources_alone'][s][m] for r in results]):.4f}" for m in ('acc', 'macro_f1', 'auroc')))
        _dump(run_dir / 'summary.json', {'folds': results, 'summary': summary,
                                         'baselines': baseline_folds, 'pooled_oof': pooled})
        log.info(f"\nWrote checkpoints, metrics and predictions to {run_dir}/")
        return summary
    finally:
        log.removeHandler(handler)
        handler.close()
