"""Tune the spiking MRI encoder on validation subjects, then score the chosen recipes once on test.

    python EncoderBenchmarks/run_tune_snn.py --configs snn_v2 snn_v2_all snn_v2_all_vol   # validation only
    python EncoderBenchmarks/run_tune_snn.py --configs snn_v2_all_vol cnn_all_vol --test --seeds 3

Same subject-level folds as ``main.py`` and the same MTL crop. Two things are done to get more out
of ~150 training subjects: ``visits='all'`` trains on every visit with that visit's own label, and
``vol > 0`` adds a second output that predicts the FreeSurfer volumes (z-scored on train) from the
image. The volumes are a training target only: at test time the network sees nothing but the scan.

Training length is fixed (last weights are kept), so validation is used for choosing recipes and
nothing else. ``sparse > 0`` penalises the firing rate (fewer spikes = less energy). Test metrics are neither computed nor printed without ``--test``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from config import cfg  # noqa: E402
from EncoderBenchmarks.common import MRIOnlyDataset, RESULTS_DIR, load_mri_only_sequences, log  # noqa: E402
from EncoderBenchmarks.encoders import CNN3DEncoder  # noqa: E402
from EncoderBenchmarks.snn_v2 import SNN3DEncoderV2  # noqa: E402
from MODULE.DataModule import make_stratified_folds, set_seed  # noqa: E402
from MODULE.MetricsModule import macro_f1  # noqa: E402
from MODULE.SNNModule import SNN3DEncoder  # noqa: E402

VOLUMES = [c for c in cfg.MRI_ROI_COLS if c != 'eTIV']     # head size is removed by the affine registration
BASE = dict(net='v2', visits='last', vol=0.0, sparse=0.0, lr=1e-3, wd=1e-2, dropout=0.1, steps=600, batch=8, kw={})
CONFIGS = {
    'snn_current': dict(net='current'),
    'snn_current_all_vol': dict(net='current', visits='all', vol=1.0),
    'cnn': dict(net='cnn'),
    'cnn_all_vol': dict(net='cnn', visits='all', vol=1.0),
    'snn_v2': dict(),
    'snn_v2_all': dict(visits='all'),
    'snn_v2_all_vol': dict(visits='all', vol=1.0),
    'snn_v2_all_vol_lr3e-3': dict(visits='all', vol=1.0, lr=3e-3),
    'snn_v2_all_vol_drop': dict(visits='all', vol=1.0, dropout=0.4),
    'snn_v2_all_vol_wide': dict(visits='all', vol=1.0, kw=dict(channels=(16, 32, 64))),
    'snn_v2_all_vol_pool4': dict(visits='all', vol=1.0, kw=dict(pool=4)),
    'snn_v2_all_vol_drop_sparse1': dict(visits='all', vol=1.0, dropout=0.4, sparse=1.0),
    'snn_v2_all_vol_drop_sparse4': dict(visits='all', vol=1.0, dropout=0.4, sparse=4.0),
    'snn_v2_all_vol_drop_T2': dict(visits='all', vol=1.0, dropout=0.4, kw=dict(T=2)),
    'cnn_all_vol_drop': dict(net='cnn', visits='all', vol=1.0, dropout=0.4),
    **{f'snn_v2_all_vol_drop_T2_sparse{w}': dict(visits='all', vol=1.0, dropout=0.4, sparse=float(w), kw=dict(T=2))
       for w in (1, 2, 4, 8, 16, 32)},      # compared by run_sparsity.py
    'cnn_v2_all_vol': dict(visits='all', vol=1.0, kw=dict(spiking=False, T=1)),
    'cnn_v2_all_vol_drop': dict(visits='all', vol=1.0, dropout=0.4, kw=dict(spiking=False, T=1)),
    'cnn_v2_all_vol_drop_lr3e-3': dict(visits='all', vol=1.0, dropout=0.4, lr=3e-3, kw=dict(spiking=False, T=1)),
    'cnn_all_vol_lr3e-3': dict(net='cnn', visits='all', vol=1.0, lr=3e-3),
    'cnn_all_vol_drop_lr3e-3': dict(net='cnn', visits='all', vol=1.0, dropout=0.4, lr=3e-3),
    'snn_v2_all_vol_T2': dict(visits='all', vol=1.0, kw=dict(T=2)),
}
NETS = {'v2': SNN3DEncoderV2, 'current': SNN3DEncoder, 'cnn': CNN3DEncoder}


class Net(nn.Module):
    """Encoder with a class head and a volume head."""

    def __init__(self, c: dict):
        super().__init__()
        steps = {} if c['net'] == 'cnn' else {'T': 4}      # default here, whatever cfg.T_STEPS is
        self.encoder = NETS[c['net']](dropout=c['dropout'], **{**steps, **c['kw']})
        self.norm = nn.LayerNorm(cfg.VIEW_FEAT_DIM)
        self.cls = nn.Linear(cfg.VIEW_FEAT_DIM, cfg.NUM_CLASSES)
        self.vol = nn.Linear(cfg.VIEW_FEAT_DIM, len(VOLUMES))

    def forward(self, x):
        h = self.norm(self.encoder(x))
        return self.cls(h), self.vol(h)


class Visits:
    """Every visit's crop, label and volumes, held on the GPU."""

    def __init__(self, sequences):
        ds = MRIOnlyDataset(sequences, visits='all')
        self.X = torch.stack([ds[i]['mri_view'].half() for i in range(len(ds))]).to(cfg.DEVICE)
        self.y = torch.tensor(ds.labels(), device=cfg.DEVICE)
        cols = [cfg.MRI_ROI_COLS.index(c) for c in VOLUMES]
        self.vol = torch.tensor(np.stack([v['mri_roi_raw'][cols] for v in ds.samples]), device=cfg.DEVICE).float()
        ends = np.cumsum([len(s) for s in sequences])
        self.rows = [np.arange(e - len(s), e) for s, e in zip(sequences, ends)]

    def pick(self, subjects, visits):
        return np.concatenate([self.rows[i] if visits == 'all' else self.rows[i][-1:] for i in subjects])


def augment(x):
    """Per-scan left-right flip, shift up to 2 voxels, intensity scale / offset (as ``augment_mri``)."""
    n = len(x)
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1, 1), x.flip(-1), x)
    x = torch.stack([torch.roll(v, tuple(torch.randint(-2, 3, (3,)).tolist()), dims=(1, 2, 3)) for v in x])
    scale = 1 + (torch.rand(n, 1, 1, 1, 1, device=x.device) - 0.5) * 0.1
    return (x * scale + (torch.rand(n, 1, 1, 1, 1, device=x.device) - 0.5) * 0.05).clamp(0, 1)


@torch.no_grad()
def predict(model, X):
    """Probabilities and volumes, averaged over the scan and its mirror image."""
    model.eval()
    probs, vols = [], []
    for x in X.split(16):
        x = x.float()
        with torch.autocast(x.device.type, enabled=x.is_cuda):
            (a, va), (b, vb) = model(x), model(x.flip(-1))
        probs.append(((a.float().softmax(1) + b.float().softmax(1)) / 2).cpu())
        vols.append(((va + vb) / 2).float().cpu())
    return torch.cat(probs).numpy(), torch.cat(vols).numpy()


def train_fold(c, d, fold, seed):
    set_seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True   # 3-D convs: much faster
    tr = d.pick(fold['train'], c['visits'])
    y, vol = d.y[tr], d.vol[tr]
    seen = ~torch.isnan(vol)
    mean = torch.nanmean(vol, 0)
    std = torch.sqrt(torch.nanmean((vol - mean) ** 2, 0))
    target = torch.where(seen, (vol - mean) / std, torch.zeros_like(vol))
    weight = (1.0 / torch.bincount(y, minlength=cfg.NUM_CLASSES).float().clamp(min=1))[y]     # class balance
    model = Net(c).to(cfg.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['wd'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, c['lr'], total_steps=c['steps'], pct_start=0.1)
    scaler = torch.amp.GradScaler(cfg.DEVICE.type, enabled=cfg.DEVICE.type == 'cuda')
    model.train()
    for _ in range(c['steps']):
        b = torch.multinomial(weight, c['batch'], replacement=True)
        with torch.autocast(cfg.DEVICE.type, enabled=cfg.DEVICE.type == 'cuda'):
            logits, pv = model(augment(d.X[torch.as_tensor(tr, device=y.device)[b]].float()))
        loss = F.cross_entropy(logits.float(), y[b], label_smoothing=0.05)
        if c['vol']:
            loss = loss + c['vol'] * (F.mse_loss(pv.float(), target[b], reduction='none') * seen[b]).sum() / seen[b].sum().clamp(min=1)
        if c['sparse']:
            loss = loss + c['sparse'] * model.encoder.firing_rate().float()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
    return model, mean.cpu().numpy(), std.cpu().numpy()


def score(y, p):
    return {'auroc': roc_auc_score(y, p, multi_class='ovr', labels=[0, 1, 2]), 'macro_f1': macro_f1(y, p.argmax(1)),
            'acc': float((p.argmax(1) == y).mean())}


def run(name, d, folds, seed, use_test):
    c = {**BASE, **CONFIGS[name]}
    out = {'config': c, 'seed': seed, 'folds': []}
    oof = np.full((len(d.rows), cfg.NUM_CLASSES), np.nan)
    t0 = time.time()
    for k, fold in enumerate(folds, 1):
        model, mean, std = train_fold(c, d, fold, seed)
        res = {}
        for part in ('train', 'val') + (('test',) if use_test else ()):
            rows = d.pick(fold[part], 'last')
            p, v = predict(model, d.X[torch.as_tensor(rows, device=d.X.device)])
            res[part] = score(d.y[torch.as_tensor(rows, device=d.y.device)].cpu().numpy(), p)
            if c['vol']:
                truth = (d.vol[torch.as_tensor(rows, device=d.vol.device)].cpu().numpy() - mean) / std
                res[part]['hippocampus_r'] = float(np.ma.corrcoef(np.ma.masked_invalid(truth[:, VOLUMES.index('Hippocampus')]),
                                                                  v[:, VOLUMES.index('Hippocampus')])[0, 1])
            if part == 'test':
                oof[fold['test']] = p
        if use_test:
            out_dir = RESULTS_DIR / 'tuned' / f'{name}_s{seed}'
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save({'config': c, 'state': model.state_dict()}, out_dir / f'fold{k}.pt')
        out['folds'].append(res)
    parts = out['folds'][0].keys()
    out['mean'] = {p: {m: float(np.mean([f[p][m] for f in out['folds']])) for m in out['folds'][0][p]} for p in parts}
    out['std'] = {p: {m: float(np.std([f[p][m] for f in out['folds']], ddof=1)) for m in out['folds'][0][p]} for p in parts}
    log.info(f"  {name:<24} s{seed} | " + ' | '.join(
        f"{p} " + ' '.join(f"{m}={v:.3f}" for m, v in out['mean'][p].items()) for p in parts)
        + f" | {time.time() - t0:.0f}s")
    return out, oof


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--configs', nargs='+', default=['snn_v2_all_vol'], choices=list(CONFIGS))
    p.add_argument('--seeds', type=int, default=1)
    p.add_argument('--steps', type=int)
    p.add_argument('--test', action='store_true', help='also score the test folds (final runs only)')
    args = p.parse_args()
    if args.steps:
        BASE['steps'] = args.steps
    sequences = load_mri_only_sequences()
    d, folds = Visits(sequences), make_stratified_folds(sequences)
    out_dir = RESULTS_DIR / 'tuned'
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.configs:
        for seed in range(args.seeds):
            out, oof = run(name, d, folds, seed, args.test)
            stem = f"{'test' if args.test else 'val'}_{name}_s{seed}"
            (out_dir / f'{stem}.json').write_text(json.dumps(out, indent=2))
            if args.test:
                np.save(out_dir / f'{stem}_oof.npy', oof)


if __name__ == '__main__':
    main()
