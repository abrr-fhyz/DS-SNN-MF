"""Can the encoder memorise a handful of scans? A network that cannot is broken, whatever the data size.

    python EncoderBenchmarks/run_memorize.py

24 subjects (8 per class), no augmentation, no dropout, plain cross-entropy. Every training
accuracy should reach 1.00. Not a performance estimate: nothing here is held out.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import cfg  # noqa: E402
from EncoderBenchmarks.common import EncoderClassifier, MRIOnlyDataset, load_mri_only_sequences, log  # noqa: E402
from EncoderBenchmarks.encoders import CNN3DEncoder  # noqa: E402
from EncoderBenchmarks.snn_v2 import SNN3DEncoderV2, production_like  # noqa: E402
from MODULE.DataModule import set_seed, subject_labels  # noqa: E402
from MODULE.SNNModule import SNN3DEncoder  # noqa: E402

VARIANTS = {
    'cnn_plain': lambda: CNN3DEncoder(dropout=0.0),
    'snn_current': lambda: SNN3DEncoder(dropout=0.0, T=4),
    'snn_v2': lambda: SNN3DEncoderV2(dropout=0.0, T=4),
    # snn_v2 with one fix removed at a time
    'v2_no_membrane_readout': lambda: SNN3DEncoderV2(dropout=0.0, T=4, readout='spike'),
    'v2_global_pool': lambda: SNN3DEncoderV2(dropout=0.0, T=4, pool=1),
    'v2_groupnorm': lambda: SNN3DEncoderV2(dropout=0.0, T=4, norm='gn'),
    'v2_sew_shortcut': lambda: SNN3DEncoderV2(dropout=0.0, T=4, shortcut='spike'),
    'v2_all_removed': lambda: production_like(dropout=0.0, T=4),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--per-class', type=int, default=8)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    args = p.parse_args()

    sequences = load_mri_only_sequences()
    y = subject_labels(sequences)
    chosen = np.concatenate([np.where(y == c)[0][:args.per_class] for c in range(cfg.NUM_CLASSES)])
    data = MRIOnlyDataset([sequences[i] for i in chosen])
    X = torch.stack([data[i]['mri_view'] for i in range(len(data))]).to(cfg.DEVICE)
    Y = torch.tensor(data.labels(), device=cfg.DEVICE)

    for name in args.variants:
        set_seed(0)
        model = EncoderClassifier(VARIANTS[name](), dropout=0.0).to(cfg.DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        t0, trace, solved = time.time(), [], None
        for step in range(1, args.steps + 1):
            model.train()
            b = torch.randperm(len(Y), device=cfg.DEVICE)[:args.batch_size]
            loss = F.cross_entropy(model(X[b]), Y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 50 == 0:
                model.eval()
                with torch.no_grad():
                    acc = float((torch.cat([model(v) for v in X.split(8)]).argmax(1) == Y).float().mean())
                trace.append(f"{acc:.2f}")
                if acc == 1.0:
                    solved = step
                    break
        log.info(f"  {name:<24} solved at step {solved or '-':>4} | acc every 50 steps {' '.join(trace)} "
                 f"| {(time.time() - t0) / step:.2f}s/step")


if __name__ == '__main__':
    main()
