"""Item 3: an ImageNet-pretrained 2.5D multi-slice CNN with attention pooling -- the architecture
expected to perform best at this cohort size (~100-200 subjects), since it leverages millions of
pretrained 2-D natural-image features instead of learning 3-D filters from scratch. Same CV
protocol as ``run_cnn_vs_snn.py`` so the result is directly comparable to its rows.

    python EncoderBenchmarks/run_best_candidate.py --folds 5 --epochs 25 --batch-size 4
    python EncoderBenchmarks/run_best_candidate.py --folds 3 --epochs 10 --batch-size 4   # quicker

Needs a one-time internet download of ResNet18 ImageNet weights via torchvision (cached locally
afterwards). Each training step runs ``batch_size * (64 / slice_stride)`` 2-D images through
ResNet18, so this script is more memory/compute hungry per sample than the other two -- reduce
``--batch-size`` or increase ``--slice-stride`` if you run out of GPU memory.

Results: ``EncoderBenchmarks/results/pretrained_2p5d_<timestamp>/summary.json``.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cfg  # noqa: E402
from EncoderBenchmarks.common import EncoderClassifier, load_mri_only_sequences, log, print_comparison, run_cv  # noqa: E402
from EncoderBenchmarks.encoders import Pretrained2p5DEncoder  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--slice-stride', type=int, default=2, help='use every Nth axial slice (speed/memory)')
    p.add_argument('--freeze-backbone', action='store_true',
                   help='also freeze the last ResNet block (only attention+head train)')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = cfg.DEVICE
    sequences = load_mri_only_sequences()
    log.info(f"  {len(sequences)} subjects with a processed MRI tensor | device={device}")
    log.info("  Loading ImageNet-pretrained ResNet18 weights (one-time download if not cached)...")

    def build():
        encoder = Pretrained2p5DEncoder(slice_stride=args.slice_stride,
                                        unfreeze_last_block=not args.freeze_backbone)
        return EncoderClassifier(encoder)

    summary = run_cv('pretrained_2p5d', build, sequences, device, folds=args.folds, epochs=args.epochs,
                     batch_size=args.batch_size, lr=args.lr, seed=args.seed, num_workers=args.num_workers)

    log.info("\n  === Pretrained 2.5D result (compare against run_cnn_vs_snn.py's rows) ===")
    print_comparison([summary])


if __name__ == '__main__':
    main()
