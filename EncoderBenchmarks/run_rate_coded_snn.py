"""Item 2: train a plain CNN3D encoder, convert it into a calibrated rate-coded spiking network
(Bernoulli input coding, activation-percentile IF thresholds), and sweep the timestep budget T
to show the accuracy-retention curve against the ANN upper bound.

    python EncoderBenchmarks/run_rate_coded_snn.py --folds 5 --epochs 40 --t-steps 4 8 16 32 64
    python EncoderBenchmarks/run_rate_coded_snn.py --folds 3 --epochs 15 --t-steps 8 16   # quicker

This is a genuinely different technique from ``run_cnn_vs_snn.py``'s ``snn_current`` row: that one
is trained end-to-end with surrogate gradients and ``SNN_INPUT_CODING='direct'`` (same real-valued
input every timestep); this one trains a plain ReLU CNN, then *converts* it post-hoc into an
integrate-and-fire network with true Bernoulli rate-coded input -- the standard ANN-to-SNN
conversion recipe.

Calibration only needs to be done once per fold (thresholds don't depend on T), so each fold
trains one ANN, calibrates one spiking encoder, then cheaply re-evaluates it at every requested T.

Results: ``EncoderBenchmarks/results/rate_coded_snn_<timestamp>/summary.json``.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from config import cfg  # noqa: E402
from EncoderBenchmarks.common import (EncoderClassifier, IMAGING_DROPOUT, load_mri_only_sequences,  # noqa: E402
                                      log, make_loaders, predict, save_results, train_and_eval_fold)
from EncoderBenchmarks.encoders import CNN3DEncoder, calibrate_and_convert  # noqa: E402
from MODULE.DataModule import make_stratified_folds, set_seed, split_sequences  # noqa: E402
from MODULE.MetricsModule import compute_metrics  # noqa: E402

_SUMMARY_KEYS = ('acc', 'macro_f1', 'bal_acc', 'auroc', 'brier', 'ece')


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--t-steps', type=int, nargs='+', default=[4, 8, 16, 32, 64],
                   help='timestep budgets to sweep when evaluating the converted spiking network')
    p.add_argument('--calibration-batches', type=int, default=8,
                   help='number of training batches used to calibrate IF thresholds')
    p.add_argument('--percentile', type=float, default=99.9,
                   help='activation percentile used for threshold calibration')
    return p.parse_args()


def _agg(metrics_list):
    return {k: {'mean': float(np.mean([m[k] for m in metrics_list])),
               'std': float(np.std([m[k] for m in metrics_list], ddof=1)) if len(metrics_list) > 1 else 0.0}
           for k in _SUMMARY_KEYS}


def main() -> None:
    args = parse_args()
    device = cfg.DEVICE
    set_seed(args.seed)
    sequences = load_mri_only_sequences()
    log.info(f"  {len(sequences)} subjects with a processed MRI tensor | device={device}")

    fold_defs = make_stratified_folds(sequences, n_folds=args.folds, seed=args.seed)
    ann_metrics = []
    per_t_metrics = {t: [] for t in args.t_steps}

    for i, idx in enumerate(fold_defs):
        log.info(f"\n  === fold {i + 1}/{args.folds} ===")
        data = split_sequences(sequences, idx)

        result, model = train_and_eval_fold(
            lambda: EncoderClassifier(CNN3DEncoder(in_ch=1, dropout=IMAGING_DROPOUT)), data, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, num_workers=args.num_workers,
            return_model=True)
        ann_metrics.append(result.test_metrics)
        log.info(f"    ANN       | test_acc={result.test_metrics['acc']:.4f} "
                 f"test_f1={result.test_metrics['macro_f1']:.4f}")

        train_loader, _, test_loader, _ = make_loaders(data, args.batch_size, args.num_workers)
        spiking = calibrate_and_convert(model.encoder, train_loader, device, T=max(args.t_steps),
                                        percentile=args.percentile, max_batches=args.calibration_batches)
        original_encoder = model.encoder
        for t in args.t_steps:
            spiking.T = t
            model.encoder = spiking
            preds = predict(model, test_loader, device)
            metrics = compute_metrics(preds)
            per_t_metrics[t].append(metrics)
            log.info(f"    SNN(T={t:>2}) | test_acc={metrics['acc']:.4f} test_f1={metrics['macro_f1']:.4f}")
        model.encoder = original_encoder

    summary = {
        'name': 'rate_coded_snn',
        'n_folds': args.folds,
        't_steps': args.t_steps,
        'ann': _agg(ann_metrics),
        'snn_by_t': {str(t): _agg(per_t_metrics[t]) for t in args.t_steps},
    }
    save_results('rate_coded_snn', summary)

    log.info("\n  === ANN vs rate-coded SNN(T) (test-set means over folds) ===")
    log.info(f"{'model':<14}{'acc':>10}{'macro_f1':>10}{'bal_acc':>10}{'auroc':>10}")
    row = summary['ann']
    log.info(f"{'ANN':<14}{row['acc']['mean']:>10.4f}{row['macro_f1']['mean']:>10.4f}"
             f"{row['bal_acc']['mean']:>10.4f}{row['auroc']['mean']:>10.4f}")
    for t in args.t_steps:
        row = summary['snn_by_t'][str(t)]
        log.info(f"{'SNN T=' + str(t):<14}{row['acc']['mean']:>10.4f}{row['macro_f1']['mean']:>10.4f}"
                 f"{row['bal_acc']['mean']:>10.4f}{row['auroc']['mean']:>10.4f}")


if __name__ == '__main__':
    main()
