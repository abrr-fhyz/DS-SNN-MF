"""Which clinical ensemble works best? Compared on inner validation splits only, never on test folds.

    python -m OtherModules.tune_clinical            # members, balance, visits. CPU only, needs no scans
    python -m OtherModules.tune_clinical --forest   # tree settings of the current members, 2-3 minutes

Inside every outer fold's train+val subjects, runs a 5-fold inner CV (25 splits in all) and compares:

* members   which classifiers vote
* balanced  whether every member treats the classes equally (``CLINICAL_BALANCE_MEMBERS``)
* fit on    every training visit, or each subject's final visit (``CLINICAL_FIT_VISITS``)
* score on  all visits combined by Dempster's rule, or the final visit (``SCORE_VISITS``)

``RF baseline`` is the forest from ``baselines.py`` on the same clinical columns. Gains are paired over
splits; the splits overlap, so treat anything below about 2 standard errors as noise. A subject in one
fold's inner splits is a test subject of another fold, so chosen settings can look slightly optimistic.
The table is also written to ``runs/clinical_tuning.txt``.

``--forest`` tries 32 combinations of ``CLINICAL_FOREST`` the same way. The best of many always looks
better than it is, so the top three are compared with the current settings again on 50 new splits, and
a change is only suggested if the gain there exceeds 2 standard errors (``runs/clinical_forest_tuning.txt``).
"""
import argparse
import itertools
import warnings

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import cfg
from MODULE.ClinicalEnsemble import _estimators, proba_to_bba
from MODULE.DataModule import ClinicalScaler, load_dataset, make_stratified_folds, subject_labels
from MODULE.DSModule import TemporalAccumulator, pignistic_probability
from MODULE.MetricsModule import confusion_matrix, per_class_f1
from OtherModules.baselines import _models

ALL = ('lgbm', 'xgb', 'catboost', 'rf', 'extratrees', 'svm')
MEMBERS = {
    'all six': ALL,
    'no svm': ('lgbm', 'xgb', 'catboost', 'rf', 'extratrees'),
    'rf + extratrees + svm': ('rf', 'extratrees', 'svm'),
    'rf + extratrees': ('rf', 'extratrees'),
    'rf only': ('rf',),
}
GRID = [dict(max_depth=d, min_samples_leaf=l, max_features=f)
        for d, l, f in itertools.product((2, 3, 4, 6), (2, 5, 10, 20), ('sqrt', None))]


def _reference():
    """Key of the settings now in config.py."""
    now = tuple(cfg.CLINICAL_ENSEMBLE_MEMBERS)
    name = next((n for n, m in MEMBERS.items() if m == now), 'all six')
    return name, 'yes', cfg.CLINICAL_FIT_VISITS, cfg.SCORE_VISITS


def _rows(sequences, visits):
    chosen = [v for s in sequences for v in (s if visits == 'all' else s[-1:])]
    return np.stack([v['clinical'] for v in chosen]).astype(np.float64), np.array([v['label'] for v in chosen])


def _combine_visits(p, lengths):
    """Per-subject probabilities after Dempster accumulation, exactly as in a clinical-only run."""
    device, ends = torch.device('cpu'), np.cumsum(lengths)
    m = proba_to_bba(torch.as_tensor(p, dtype=torch.float32), cap=cfg.CLINICAL_EVIDENCE_CAP_STANDALONE)
    acc = TemporalAccumulator(len(lengths), device)
    for t in range(max(lengths)):
        real = torch.tensor([t < n for n in lengths])
        idx = torch.tensor([e - n + min(t, n - 1) for e, n in zip(ends, lengths)])
        acc.accumulate(m[idx], mask=real)
    return pignistic_probability(acc.m_acc).numpy()


def _score(y, p):
    f1 = per_class_f1(confusion_matrix(y, p.argmax(1)))
    p = p / p.sum(axis=1, keepdims=True)
    return float(f1.mean()), roc_auc_score(y, p, multi_class='ovr', labels=[0, 1, 2]), float(f1[2])


def evaluate(sequences, folds, inner=5):
    """{(members, balanced, fit on, score on): [(macro-F1, AUROC, AD F1) per inner split]}"""
    y, scores, saved = subject_labels(sequences), {}, cfg.CLINICAL_BALANCE_MEMBERS
    try:
        for k, fold in enumerate(folds):
            pool = np.sort(np.concatenate([fold['train'], fold['val']]))
            for tr, va in StratifiedKFold(inner, shuffle=True, random_state=cfg.SEED + k).split(pool, y[pool]):
                train = [sequences[i] for i in pool[tr]]
                scaler = ClinicalScaler().fit(train)
                train, val = scaler.transform(train), scaler.transform([sequences[i] for i in pool[va]])
                X_val, _ = _rows(val, 'all')
                y_val, lengths = y[pool[va]], [len(s) for s in val]
                last = np.cumsum(lengths) - 1
                for fit_on in ('all', 'last'):
                    X, labels = _rows(train, fit_on)
                    for balanced in (True, False):
                        cfg.CLINICAL_BALANCE_MEMBERS = balanced
                        proba = {n: est.fit(X, labels).predict_proba(X_val) for n, est in _estimators(cfg.SEED, ALL)}
                        for name, members in MEMBERS.items():
                            used = [proba[m] for m in members if m in proba]
                            if not balanced and name != 'all six':
                                continue                      # the unbalanced ensemble is only a reference
                            p = np.mean(used, axis=0)
                            for score_on, q in (('all', _combine_visits(p, lengths)), ('last', p[last])):
                                key = (name, 'yes' if balanced else 'no', fit_on, score_on)
                                scores.setdefault(key, []).append(_score(y_val, q))
                X, labels = _rows(train, 'last')
                rf = _models(cfg.SEED + k)['rf'].fit(X, labels).predict_proba(X_val[last])
                scores.setdefault(('RF baseline', 'yes', 'last', 'last'), []).append(_score(y_val, rf))
            print(f"  outer fold {k + 1}/{len(folds)} done", flush=True)
    finally:
        cfg.CLINICAL_BALANCE_MEMBERS = saved
    return scores


def report(scores):
    reference = _reference()
    ref = np.array(scores[reference])[:, 0]
    lines = [f"Clinical inputs: {list(cfg.CLINICAL_COLS)} | {len(ref)} inner validation splits, no test folds",
             f"{'members':<23}{'balanced':<10}{'fit on':<8}{'score on':<10}{'macro-F1':>9}{'AUROC':>8}{'AD F1':>8}"
             f"   gain in macro-F1 over current"]
    for key, rows in sorted(scores.items(), key=lambda kv: -np.mean([r[0] for r in kv[1]])):
        r = np.array(rows)
        gain = r[:, 0] - ref
        note = 'current settings' if key == reference else \
            f"{gain.mean():+.3f} (standard error {gain.std(ddof=1) / np.sqrt(len(gain)):.3f})"
        lines.append(f"{key[0]:<23}{key[1]:<10}{key[2]:<8}{key[3]:<10}{r[:, 0].mean():>9.3f}{r[:, 1].mean():>8.3f}"
                     f"{r[:, 2].mean():>8.3f}   {note}")
    return '\n'.join(lines)


def _splits(sequences, folds, inner, seed):
    y = subject_labels(sequences)
    for k, fold in enumerate(folds):
        pool = np.sort(np.concatenate([fold['train'], fold['val']]))
        for tr, va in StratifiedKFold(inner, shuffle=True, random_state=seed + k).split(pool, y[pool]):
            yield pool[tr], pool[va]


def _forest_split(train, val, settings, members, fit_on, score_on):
    """Scores of every forest setting on one split."""
    scaler = ClinicalScaler().fit(train)
    train, val = scaler.transform(train), scaler.transform(val)
    (X, labels), (X_val, _) = _rows(train, fit_on), _rows(val, 'all')
    y_val, lengths = subject_labels(val), [len(s) for s in val]
    out = []
    for s in settings:      # passed on explicitly: a parallel worker does not see changes made to cfg here
        p = np.mean([est.fit(X, labels).predict_proba(X_val) for _, est in _estimators(cfg.SEED, members, s)], axis=0)
        out.append(_score(y_val, _combine_visits(p, lengths) if score_on == 'all' else p[np.cumsum(lengths) - 1]))
    return out


def _forest_scores(sequences, splits, settings, jobs):
    """(settings, splits, 3) array of macro-F1, AUROC and AD F1."""
    rows = Parallel(n_jobs=jobs)(
        delayed(_forest_split)([sequences[i] for i in tr], [sequences[i] for i in va], settings,
                               tuple(cfg.CLINICAL_ENSEMBLE_MEMBERS), cfg.CLINICAL_FIT_VISITS, cfg.SCORE_VISITS)
        for tr, va in splits)
    return np.array(rows).transpose(1, 0, 2)


def _forest_table(title, settings, scores):
    """Table sorted by macro-F1, plus gain and standard error per setting. Row 0 of ``scores`` is current."""
    gains = scores[:, :, 0] - scores[0, :, 0]
    mean, se = gains.mean(1), gains.std(1, ddof=1) / np.sqrt(gains.shape[1])
    lines = [title, f"{'max_depth':>9}{'min_leaf':>10}{'max_features':>14}{'macro-F1':>10}{'AUROC':>8}{'AD F1':>8}"
                    f"   gain in macro-F1 over current"]
    for i in np.argsort(-scores[:, :, 0].mean(1), kind='stable'):
        s, (f1, auc, ad) = settings[i], scores[i].mean(0)
        note = 'current settings' if i == 0 else f"{mean[i]:+.3f} (standard error {se[i]:.3f})"
        lines.append(f"{str(s['max_depth']):>9}{s['min_samples_leaf']:>10}{str(s['max_features'] or 'all'):>14}"
                     f"{f1:>10.3f}{auc:>8.3f}{ad:>8.3f}   {note}")
    return lines, mean, se


def tune_forest(sequences, folds, inner=5, grid=GRID, jobs=4):
    now = dict(cfg.CLINICAL_FOREST)
    settings = [now] + [s for s in grid if s != now]
    search = _forest_scores(sequences, list(_splits(sequences, folds, inner, cfg.SEED)), settings, jobs)
    lines, mean, _ = _forest_table(f"SEARCH | members {list(cfg.CLINICAL_ENSEMBLE_MEMBERS)} | {search.shape[1]} "
                                   "inner validation splits, no test folds", settings, search)
    finalists = [now] + [settings[i] for i in np.argsort(-mean, kind='stable') if i != 0][:3]
    fresh = [s for r in (1, 2) for s in _splits(sequences, folds, inner, cfg.SEED + 1000 * r)]
    more, mean, se = _forest_table(f"\nCHECK | top three on {len(fresh)} new splits", finalists,
                                   _forest_scores(sequences, fresh, finalists, jobs))
    best = 1 + int(np.argmax(mean[1:]))
    verdict = f"\nSuggested: CLINICAL_FOREST = {finalists[best]}" if mean[best] > 2 * se[best] else \
        f"\nSuggested: keep CLINICAL_FOREST = {now} (no gain above 2 standard errors)"
    return '\n'.join(lines + more + [verdict])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--forest', action='store_true', help='tune the tree settings of the current members')
    args = p.parse_args()
    warnings.filterwarnings('ignore')
    sequences = load_dataset()
    folds = make_stratified_folds(sequences, cfg.N_FOLDS, cfg.SPLIT_SEED, cfg.CV_VAL_FRAC)
    text = tune_forest(sequences, folds) if args.forest else report(evaluate(sequences, folds))
    print('\n' + text)
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = cfg.OUT_DIR / ('clinical_forest_tuning.txt' if args.forest else 'clinical_tuning.txt')
    out.write_text(text + '\n', encoding='utf-8')
    print(f"\nSaved to {out}")


if __name__ == '__main__':
    main()
