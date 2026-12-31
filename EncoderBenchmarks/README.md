# Encoder benchmarks

Tests that decided how the imaging encoders in the main pipeline are built. Task: CN / MCI / AD on
OASIS-3, 217 subjects (PET 94, CT 95), 5 folds split by subject. MRI unless stated otherwise.

## Settings in the pipeline

| | MRI | PET | CT |
|---|---:|---:|---:|
| Spike penalty | 16 | 16 | 4 |
| Dropout | 0.4 | 0.4 | 0.4 |
| Training steps | 600 | 600 | 600 |
| Learning rate | 1e-3 | 1e-3 | 1e-3 |
| Region loss | 1 | 1 | 1 |
| Normalisation | BatchNorm | GroupNorm | GroupNorm |
| Time steps | 2 | 2 | 2 |

## What we found, and what it changed

| Finding | Design decision |
|---|---|
| The old SNN could not memorise 24 scans in 400 steps; the repaired one needs 100 | Replace the encoder: membrane readout, membrane shortcut, BatchNorm, 2x2x2 pooling |
| The repaired SNN is as accurate as a CNN with the same repairs | Keep the SNN, but do not claim it is more accurate |
| 2 time steps score as well as 4 | `T_STEPS = 2` |
| With memory access counted, the SNN used more energy than the CNN because it fired too often | Penalise spikes during training |
| A spike penalty of 16 cuts firing from 35% to 14%, for about 0.03 less test AUROC | `SPIKE_PENALTY = 16` for MRI |
| Penalties also cut PET and CT firing about fivefold, with no loss of validation AUROC | 16 for PET, 4 for CT |
| Converting a trained CNN into an SNN fell to near guessing | Train the SNN directly |

### Accuracy on unseen subjects (test folds, mean of 3 seeds)

| Network | AUROC | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| Repaired SNN, no penalty | 0.736 | 0.520 | 0.579 |
| Repaired SNN, penalty 1 | 0.737 | 0.528 | 0.579 |
| **Repaired SNN, penalty 16** (used in the pipeline) | **0.709** | **0.524** | **0.559** |
| CNN with the same repairs | 0.716 | 0.510 | 0.552 |
| Plain CNN | 0.715 | 0.484 | 0.530 |
| Old SNN (1 seed) | 0.578 | 0.174 | 0.368 |

AUROC 0.5 is guessing. Always answering CN gives 0.52 accuracy. AUROC varies by about 0.05 between
folds, so SNN against CNN is a tie with or without the penalty. Penalty 16 lowered AUROC in all three
seeds, by 0.027 on average, while macro-F1 did not change. Validation had not shown this cost.

### Choosing the MRI spike penalty (validation, not test)

| Penalty | Seeds | AUROC | Macro-F1 | Firing rate | Energy, 8-bit + memory (mJ) |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.769 | 0.505 | 34.4% | 1.351 |
| 1 | 1 | 0.748 | 0.506 | 30.9% | 1.161 |
| 2 | 1 | 0.740 | 0.480 | 28.1% | 1.036 |
| 4 | 1 | 0.745 | 0.468 | 23.8% | 0.863 |
| 8 | 1 | 0.730 | 0.451 | 18.1% | 0.682 |
| **16** | **5** | **0.761** | **0.522** | **15.4%** | **0.571** |
| 32 | 1 | 0.718 | 0.504 | 9.8% | 0.451 |

One seed is noisy: penalty 16 ranged from 0.728 to 0.800. On the three seeds that both have, AUROC is
0.767 without a penalty and 0.768 with 16; macro-F1 is 0.551 and 0.538.

### Tuning PET and CT (validation, 10 splits)

One setting changed at a time, starting from penalty 0. Brackets: standard error of the AUROC change.

| Setting | PET AUROC | Change | PET firing | CT AUROC | Change | CT firing |
|---|---:|---:|---:|---:|---:|---:|
| Start (penalty 0) | 0.744 | - | 32.1% | 0.537 | - | 31.1% |
| Penalty 4 | 0.747 | +0.003 (0.017) | 10.5% | **0.575** | **+0.038 (0.015)** | **6.5%** |
| Penalty 16 | **0.772** | **+0.028 (0.016)** | **6.4%** | 0.537 | -0.001 (0.023) | 4.2% |
| Dropout 0.1 | 0.731 | -0.013 (0.020) | 32.3% | 0.537 | -0.000 (0.014) | 32.3% |
| Steps 300 | 0.704 | -0.040 (0.026) | 32.6% | 0.556 | +0.019 (0.012) | 32.7% |
| Steps 1200 | 0.678 | -0.067 (0.013) | 30.4% | 0.547 | +0.010 (0.026) | 31.8% |
| Learning rate 3e-4 | 0.749 | +0.004 (0.015) | 32.3% | not run | | |
| Region loss 3 | 0.759 | +0.015 (0.009) | 31.4% | not run | | |
| Measured values only, no network | 0.742 | -0.002 (0.021) | - | 0.540 | +0.003 (0.016) | - |

CT stays close to guessing (0.5) with every setting. Firing here is averaged over layers, as in the
`main.py` log; the MRI and energy tables average over neurons, which gives higher numbers.

### Energy per MRI scan (mJ, test scans)

| What is counted | CNN | SNN, no penalty | SNN, penalty 16 | Saved by the SNN (penalty 16) |
|---|---:|---:|---:|---:|
| 32-bit arithmetic | 1.530 | 0.462 | 0.341 | **1.189 (78%)** |
| 32-bit arithmetic, CNN skips zeros | 0.851 | 0.462 | 0.341 | **0.510 (60%)** |
| 8-bit arithmetic + memory | 0.935 | 1.372 | 0.520 | **0.415 (44%)** |
| 8-bit arithmetic + memory, CNN skips zeros | 0.522 | 1.372 | 0.520 | 0.002 (0%) |
| Measured on our GPU | 51 | 157 | 160 | **-109 (uses 3.1x more)** |

### Energy of the whole fusion model (mJ, one visit with all scans)

Each pipeline SNN against a CNN of the same shape.

| Source | Firing | CNN, 32-bit | SNN, 32-bit | Saved | CNN, 8-bit + memory | SNN, 8-bit + memory | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| MRI | 13.0% | 1.530 | 0.339 | 1.192 (78%) | 0.935 | 0.505 | 0.430 (46%) |
| PET | 7.5% | 1.559 | 0.369 | 1.190 (76%) | 0.953 | 0.470 | 0.483 (51%) |
| CT | 8.3% | 1.559 | 0.363 | 1.196 (77%) | 0.953 | 0.430 | 0.523 (55%) |
| Clinical | - | no network | no network | 0 | no network | no network | 0 |
| **Total** | | **4.648** | **1.070** | **3.578 (77%)** | **2.841** | **1.405** | **1.436 (51%)** |

- All rows except the GPU one are estimates: counted operations x published 45 nm chip costs.
- MRI is the mean of 5 folds; PET and CT are one fold each. After the final run, refresh with
  `python EncoderBenchmarks/run_energy.py --pipeline runs/<full run>`.

## Clinical ensemble

Not an image test, but kept here with the other design choices. Inputs: age, education, sex and APOE4;
25 inner validation splits, no test folds.

| Members | Macro-F1 | AUROC | AD F1 |
|---|---:|---:|---:|
| **RF + ExtraTrees** (used in the pipeline) | **0.450** | **0.670** | **0.312** |
| RF only | 0.450 | 0.664 | 0.314 |
| All six, used before | 0.433 | 0.664 | 0.279 |
| RF baseline, final visit only | 0.427 | 0.634 | 0.283 |

- The gain over all six is +0.017 with a standard error of 0.012, so it is not conclusive.
- Combining all visits scored higher than using the final visit for every member set, so
  `SCORE_VISITS = 'all'` stays.
- On split seed 42 the ensemble scores below logistic regression (0.420 against 0.451). Over 19 other
  seeds it averages 0.449 against 0.419 and wins 16 times.

## Files

| File | Purpose |
|---|---|
| `run_memorize.py` | Can a network memorise 24 scans? Undoes one repair at a time |
| `run_tune_snn.py` | Compares training recipes on validation; `--test` scores the chosen ones |
| `run_sparsity.py` | Compares spike penalties on validation |
| `run_tune_pet_ct.py` | Tunes PET or CT training on validation; prints the line for `cfg.SOURCE_SETTINGS` |
| `run_energy.py` | Energy per scan: `--configs` for benchmark weights, `--pipeline` for a `main.py` run |
| `snn_v2.py` | Explains the repairs. The code itself is `SNN3DEncoderV2` in `MODULE/SNNModule.py` |
| `encoders.py`, `common.py` | CNN and other comparison networks; shared data loading and training |
| `run_cnn_vs_snn.py`, `run_rate_coded_snn.py`, `run_best_candidate.py` | Earlier tests: old SNN against CNN, CNN-to-SNN conversion, pretrained ResNet18 |

Results are in `results/` (gitignored, only on this computer). Start with `results_summary.txt`, which has
every encoder table in one place, and `clinical_tuning_summary.txt`. The rest: `memorize.txt` (memorisation, test and
energy logs), `sparsity_sweep.txt`, `tune_pet.txt`, `tune_ct.txt`, `summary` (earlier tests) and `tuned/` (all scores and weights).

In config names, `snn_v2` / `cnn_v2` = repaired, `snn_current` = old SNN, `_all` = trained on every
visit, `_vol` = also learns to predict brain volumes, `_drop` = dropout 0.4, `_T2` = 2 time steps,
`_sparse16` = spike penalty 16.
