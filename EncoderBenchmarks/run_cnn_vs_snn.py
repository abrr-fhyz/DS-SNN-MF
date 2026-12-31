"""Item 1: the current spiking encoder vs. an equivalent plain CNN, on identical subject-level
folds/seeds, MRI-only (same 64^3 MTL crop the production SNN sees).

    python EncoderBenchmarks/run_cnn_vs_snn.py --folds 5 --epochs 40
    python EncoderBenchmarks/run_cnn_vs_snn.py --folds 3 --epochs 15   # quicker smoke test

Trains ``MODULE.SNNModule.SNN3DEncoder`` (imported unmodified -- this is literally the production
spiking encoder) and the new ``EncoderBenchmarks.encoders.CNN3DEncoder`` (same macro-architecture
and channel widths, plain Conv3d+GroupNorm+ReLU, no PLIF neurons) back to back, with the same
data, folds, seed and training recipe, so the only variable is the encoder itself.

Results: ``EncoderBenchmarks/results/snn_current_<timestamp>/summary.json`` and
``EncoderBenchmarks/results/cnn_plain_<timestamp>/summary.json``.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cfg  # noqa: E402
from EncoderBenchmarks.common import (EncoderClassifier, IMAGING_DROPOUT, load_mri_only_sequences,  # noqa: E402
                                      log, print_comparison, run_cv)
from EncoderBenchmarks.encoders import CNN3DEncoder  # noqa: E402
from MODULE.SNNModule import SNN3DEncoder  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-workers', type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = cfg.DEVICE
    sequences = load_mri_only_sequences()
    log.info(f"  {len(sequences)} subjects with a processed MRI tensor | device={device}")

    rows = []
    for name, build in (
        ('snn_current', lambda: EncoderClassifier(SNN3DEncoder(in_ch=1, T=4, dropout=IMAGING_DROPOUT))),
        ('cnn_plain', lambda: EncoderClassifier(CNN3DEncoder(in_ch=1, dropout=IMAGING_DROPOUT))),
    ):
        log.info(f"\n  === {name} ===")
        summary = run_cv(name, build, sequences, device, folds=args.folds, epochs=args.epochs,
                         batch_size=args.batch_size, lr=args.lr, seed=args.seed, num_workers=args.num_workers)
        rows.append(summary)

    log.info("\n  === CNN vs SNN comparison (test-set means over folds) ===")
    print_comparison(rows)


if __name__ == '__main__':
    main()
