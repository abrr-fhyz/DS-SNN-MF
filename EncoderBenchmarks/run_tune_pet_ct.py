"""Find the training settings for the PET and CT encoders, on validation subjects only.

    python -W ignore EncoderBenchmarks/run_tune_pet_ct.py --source pet
    python -W ignore EncoderBenchmarks/run_tune_pet_ct.py --source ct
    python -W ignore EncoderBenchmarks/run_tune_pet_ct.py --source pet --configs "batch norm"

Every fit goes through the pipeline's own single-source training, so a winning line can be pasted into
``cfg.SOURCE_SETTINGS``. Inside each outer fold's train+val subjects that have the scan, ``--splits``
train/validation splits (75/25) are made; all settings see the same splits. Test folds are never scored,
but a validation subject of one fold is a test subject of another, so results can look slightly optimistic.

``values only`` is a logistic regression on the scan's regional measurements, without any network. An
encoder that does not beat it is not adding anything.

Results are saved after every setting to ``results/tuned/tune_<source>.json``; settings already in it
with the same ``--splits`` and the same current settings are skipped, so the script can be stopped and
restarted. ``--fresh`` starts over.
"""
import argparse
import functools
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import ExperimentModule as exp  # noqa: E402
import MODULE.DataModule as data  # noqa: E402
from config import cfg  # noqa: E402
from MODULE.MetricsModule import macro_auroc, macro_f1  # noqa: E402
from MODULE.RegionModule import attach_regions  # noqa: E402

RESULTS = Path(__file__).resolve().parent / 'results' / 'tuned'
SETTINGS = {
    'now': {},
    'batch norm': dict(PET_CT_NORM='bn'),
    'penalty 0': dict(SPIKE_PENALTY=0.0),
    'penalty 4': dict(SPIKE_PENALTY=4.0),
    'penalty 16': dict(SPIKE_PENALTY=16.0),
    'steps 300': dict(IMAGING_STEPS=300),
    'steps 1200': dict(IMAGING_STEPS=1200, NUM_EPOCHS=100),
    'dropout 0.1': dict(ENCODER_DROPOUT=0.1),
    'lr 3e-4': dict(STANDALONE_IMAGING_LR=3e-4),
    'region loss 3': dict(REGION_LOSS=3.0),
}


def settings_for(source, name):
    """Overrides for ``cfg.SOURCE_SETTINGS[source]``; ``SPIKE_PENALTY`` there is a per-source dict."""
    own = {**cfg.SOURCE_SETTINGS.get(source, {}), **SETTINGS[name]}
    if isinstance(own.get('SPIKE_PENALTY'), float):
        own['SPIKE_PENALTY'] = {**cfg.SPIKE_PENALTY, source: own['SPIKE_PENALTY']}
    return own


def make_splits(source, per_fold):
    """Scaled train / validation data; subjects without the scan are left out."""
    sequences = data.load_dataset()
    folds = data.make_stratified_folds(sequences, cfg.N_FOLDS, cfg.SPLIT_SEED, cfg.CV_VAL_FRAC)
    cfg.ABLATION = source
    scanned = {i: seq for i, s in enumerate(sequences) for seq in exp._drop_unscanned([s])}
    keys = list(scanned)
    scanned = dict(zip(keys, attach_regions([scanned[i] for i in keys])))
    for k, fold in enumerate(folds):
        pool = np.array([i for i in sorted([*fold['train'], *fold['val']]) if i in scanned])
        y = np.array([scanned[i][-1]['label'] for i in pool])
        inner = StratifiedKFold(4, shuffle=True, random_state=cfg.SEED + k).split(pool, y)
        for tr, va in list(inner)[:per_fold]:
            rows = [scanned[i] for i in [*pool[tr], *pool[va]]]
            held = range(len(tr), len(rows))
            yield data.split_sequences(rows, {'train': range(len(tr)), 'val': held, 'test': held})


def score(y, p, rate=float('nan')):
    return [macro_auroc(p, y), macro_f1(y, p.argmax(1)), rate]


def fit_network(split, source, own, path):
    cfg.SOURCE_SETTINGS = {**cfg.SOURCE_SETTINGS, source: own}
    data.set_seed(cfg.SEED)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True      # much faster
    result, preds = exp.run_split(split, cfg.DEVICE, path)
    return score(preds.labels, preds.probs, result['test_firing_rate'][source])


def fit_values(split, source):
    def rows(part):
        return np.array([s[-1][f'{source}_roi'] for s in split[part]]), np.array([s[-1]['label'] for s in split[part]])
    (X, y), (X_val, y_val) = rows('train'), rows('val')
    return score(y_val, LogisticRegression(class_weight='balanced').fit(X, y).predict_proba(X_val))


def report(source, results):
    now = np.array(results['now']) if 'now' in results else None
    lines = [f"{source.upper()} | validation only | {len(next(iter(results.values())))} splits | sorted by AUROC",
             f"{'setting':<16}{'AUROC':>8}{'macro-F1':>10}{'firing rate':>13}   change in AUROC from now (standard error)"]
    better = []
    for name, rows in sorted(results.items(), key=lambda kv: -np.mean([r[0] for r in kv[1]])):
        r = np.array(rows, dtype=float)
        note = ''
        if now is not None and name != 'now' and len(r) == len(now):
            gain = r[:, 0] - now[:, 0]
            se = gain.std(ddof=1) / np.sqrt(len(gain)) if len(gain) > 1 else float('nan')
            note = f"{gain.mean():+.3f} ({se:.3f})"
            better += [name] if name != 'values only' and gain.mean() > 2 * se else []
        rate = '-' if np.isnan(r[:, 2]).all() else f"{r[:, 2].mean():.1%}"
        lines.append(f"{name:<16}{r[:, 0].mean():>8.3f}{r[:, 1].mean():>10.3f}{rate:>13}   {note or 'current settings'}")
    if better:
        lines.append(f"\nSuggested: cfg.SOURCE_SETTINGS[{source!r}] = {settings_for(source, better[0])}")
    else:
        lines.append("\nNo setting beats the current ones by more than 2 standard errors: keep them. A spike penalty "
                     "that costs no AUROC is still worth taking, because it saves energy.")
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', choices=['pet', 'ct'], required=True)
    p.add_argument('--configs', nargs='+', choices=list(SETTINGS), default=list(SETTINGS))
    p.add_argument('--splits', type=int, choices=[1, 2, 3, 4], default=2, help='validation splits per outer fold')
    p.add_argument('--fresh', action='store_true', help='ignore saved results')
    args = p.parse_args()

    # Each scan is read once, and the unused sources take no memory. Neither changes the training.
    data.load_volume_tensor = functools.lru_cache(maxsize=None)(data.load_volume_tensor)
    data._zero_volume = lambda channels: torch.zeros(channels, 1, 1, 1)
    original = cfg.SOURCE_SETTINGS
    splits = list(make_splits(args.source, args.splits))
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f'tune_{args.source}.json'
    saved = json.loads(out.read_text()) if out.exists() and not args.fresh else {}
    key = f'{args.splits} splits per fold, now = penalty {cfg.SPIKE_PENALTY[args.source]:g} {original.get(args.source) or ""}'.strip()
    results = saved.setdefault(key, {})
    results['values only'] = [fit_values(s, args.source) for s in splits]
    logging.disable(logging.INFO)
    with tempfile.TemporaryDirectory() as tmp:
        for name in dict.fromkeys(['now', *args.configs]):
            if name in results:
                print(f"{name}: already done", flush=True)
                continue
            t0, rows = time.time(), []
            for split in splits:
                cfg.SOURCE_SETTINGS = original
                rows.append(fit_network(split, args.source, settings_for(args.source, name), str(Path(tmp) / 'm.pt')))
            cfg.SOURCE_SETTINGS = original
            results[name] = rows
            out.write_text(json.dumps(saved, indent=1))
            print(f"{name}: AUROC {np.mean([r[0] for r in rows]):.3f} | {time.time() - t0:.0f}s", flush=True)
    text = report(args.source, results)
    print('\n' + text)
    (RESULTS.parent / f'tune_{args.source}.txt').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
