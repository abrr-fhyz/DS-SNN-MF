"""How strongly can spiking be penalised before accuracy drops?

    python -W ignore EncoderBenchmarks/run_sparsity.py                        # weights 0 1 2 4 8 16 32
    python -W ignore EncoderBenchmarks/run_sparsity.py --weights 0 8 --seeds 3

Trains the best SNN recipe (``snn_v2_all_vol_drop_T2``) with ``loss + weight x mean firing rate`` and
reports, on **validation subjects only**, accuracy, firing rate and estimated energy per scan. Weight
0 is the unpenalised SNN. Test folds are never touched; the commands for that are printed at the end.

Results go to ``results/tuned/sparsity_sweep.json`` after every weight, so an interrupted sweep keeps
what it finished, and a later call with other weights or seeds adds to the same file.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from EncoderBenchmarks.common import RESULTS_DIR, load_mri_only_sequences, log  # noqa: E402
from EncoderBenchmarks.run_energy import count, energy  # noqa: E402
from EncoderBenchmarks.run_tune_snn import BASE, CONFIGS, Visits, predict, score, train_fold  # noqa: E402
from MODULE.DataModule import make_stratified_folds  # noqa: E402

RECIPE = 'snn_v2_all_vol_drop_T2'
AUROC_TOLERANCE = 0.02            # a drop this small is within the noise of these validation sets
OUT = RESULTS_DIR / 'tuned' / 'sparsity_sweep.json'
CNN_ENERGY = RESULTS_DIR / 'tuned' / 'energy.json'


def sweep_one(weight, d, folds, seed):
    """Mean over folds of validation scores, firing rate and energy."""
    c = {**BASE, **CONFIGS[RECIPE], 'sparse': weight}
    rows = []
    for fold in folds:
        model, _, _ = train_fold(c, d, fold, seed)
        idx = torch.as_tensor(d.pick(fold['val'], 'last'), device=d.X.device)
        probs, _ = predict(model, d.X[idx])
        ops = count(model, d.X[idx])
        rows.append({**score(d.y[idx].cpu().numpy(), probs), 'rate': ops['rate'], **energy(ops)})
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def report(results):
    """One line per weight, averaged over the seeds that were run."""
    table = {}
    for weight in sorted({float(k.split('_s')[0]) for k in results}):
        runs = [r for k, r in results.items() if float(k.split('_s')[0]) == weight]
        table[weight] = {**{m: float(np.mean([r[m] for r in runs])) for m in runs[0]}, 'seeds': len(runs)}
    log.info(f"\n  VALIDATION scores, mean over folds and seeds. Energy in mJ per scan, lower is better.\n"
             f"  {'network':<20}{'seeds':>6}{'AUROC':>8}{'macro-F1':>10}{'firing rate':>13}"
             f"{'32-bit arithmetic':>19}{'8-bit + memory':>16}")
    for weight, r in table.items():
        log.info(f"  {f'SNN, penalty {weight:g}':<20}{r['seeds']:>6}{r['auroc']:>8.3f}{r['macro_f1']:>10.3f}"
                 f"{r['rate']:>13.1%}{r['arith_fp32']:>19.3f}{r['int8_memory']:>16.3f}")
    if CNN_ENERGY.exists():
        saved = json.loads(CNN_ENERGY.read_text())
        for key, label in (('cnn_v2_all_vol', 'CNN'), ('cnn_v2_all_vol skip0', 'CNN, zeros skipped')):
            if key in saved:
                e = saved[key]['energy_mJ']
                log.info(f"  {label:<20}{'':>37}{e['arith_fp32']:>19.3f}{e['int8_memory']:>16.3f}")
    if 0.0 not in table:
        log.info("  Add weight 0 to get a suggestion.")
        return
    good = [w for w, r in table.items() if r['auroc'] >= table[0.0]['auroc'] - AUROC_TOLERANCE]
    best = min(good, key=lambda w: table[w]['int8_memory'])
    log.info(f"\n  Suggested: penalty {best:g} (lowest energy with AUROC within {AUROC_TOLERANCE} of no penalty).")
    name = RECIPE if best == 0 else f'{RECIPE}_sparse{best:g}'
    if best == 0:
        log.info("  No penalty saved energy without losing accuracy.")
    elif name in CONFIGS:
        log.info("  Check macro-F1 too. Then score that one choice, once, on the test folds:\n"
                 f"    python -W ignore EncoderBenchmarks/run_tune_snn.py --test --seeds 3 --configs {name}\n"
                 f"    python -W ignore EncoderBenchmarks/run_energy.py --gpu --configs {name}")
    else:
        log.info(f"  To test it, add '{name}' to CONFIGS in run_tune_snn.py.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', type=float, nargs='+', default=[0, 1, 2, 4, 8, 16, 32])
    p.add_argument('--seeds', type=int, default=1)
    args = p.parse_args()
    sequences = load_mri_only_sequences()
    d, folds = Visits(sequences), make_stratified_folds(sequences)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for seed in range(args.seeds):
        for weight in args.weights:
            r = sweep_one(weight, d, folds, seed)
            results[f'{weight:g}_s{seed}'] = r
            OUT.write_text(json.dumps(results, indent=2))
            log.info(f"  penalty {weight:g} seed {seed}: val AUROC {r['auroc']:.3f}, macro-F1 {r['macro_f1']:.3f}, "
                     f"firing rate {r['rate']:.1%}")
    report(results)
    log.info(f"\n  Saved to {OUT}")


if __name__ == '__main__':
    main()
