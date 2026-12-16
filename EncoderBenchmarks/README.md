# Encoder architecture benchmarks

Three independent, self-contained MRI-only classification tests, built to answer: *is the
production spiking encoder architecturally helping, and what would perform better?* Nothing in
this directory is imported by, or changes the behaviour of, the main pipeline (`main.py`,
`ExperimentModule.py`, `MODULE/`) -- it only reads a few of their helper functions (dataset
loading, MRI view cropping, augmentation, metrics).

## Training recipe notes

MRI-only training uses the imaging-only schedule from `ExperimentModule`: dropout `0.10`,
`WeightedRandomSampler` for class balance, and **unweighted** cross-entropy (no inverse-frequency
loss weights). Applying both sampler and loss weights previously collapsed every fold to
always-predict-AD. Epoch logs include `val_pred_counts` / test `pred_counts` so a single-class
collapse is obvious immediately.

## Scope

- **MRI-only.** All three scripts classify CN/MCI/AD from the same 64^3 MTL crop the production
  SNN branch sees (`extract_view(mri, cfg.MRI_VIEWS['mtl'], cfg.VIEW_SHAPE)`), with no clinical,
  PET or CT branch and no Dempster-Shafer fusion. This isolates the image-encoder architecture
  question cleanly; clinical/PET/CT fusion is a separate concern already handled by `main.py`.
- **Whatever is actually preprocessed.** Each script calls `common.load_mri_only_sequences()`,
  which loads every OASIS-3 visit with a usable CDR and then drops any visit whose MRI tensor
  isn't on disk yet (checked via `MODULE.DataModule.processed_tensor_path(...).exists()`). 
- Subject-level stratified k-fold CV (`MODULE.DataModule.make_stratified_folds`), the same
  protocol `main.py` uses, so these numbers are comparable to its reported metrics.

## What each script tests

| Script | Tests | Technique |
|---|---|---|
| `run_cnn_vs_snn.py` | Item 1: is the spiking mechanism itself helping? | Trains the *current* `MODULE.SNNModule.SNN3DEncoder` (imported unmodified) and a same-shape plain `CNN3DEncoder` (Conv3d+GroupNorm+ReLU, no PLIF neurons) back to back on identical folds/seeds. |
| `run_rate_coded_snn.py` | Item 2: how well does a proper ANN-to-SNN conversion hold up? | Trains a plain CNN, then converts it into a calibrated, Bernoulli-rate-coded integrate-and-fire network (percentile-threshold calibration), sweeping the timestep budget `T`. A genuinely different technique from `run_cnn_vs_snn.py`'s SNN row (that one is trained end-to-end with surrogate gradients and non-rate-coded input). |
| `run_best_candidate.py` | Item 3: what's expected to perform best at this cohort size? | An ImageNet-pretrained 2.5D multi-slice ResNet18 with attention pooling across slices -- leverages pretrained 2-D features rather than learning 3-D filters from ~100-200 subjects. Needs a one-time internet download of weights. |

## Running

```bash
# From the repo root:
python EncoderBenchmarks/run_cnn_vs_snn.py --folds 5 --epochs 40
python EncoderBenchmarks/run_rate_coded_snn.py --folds 5 --epochs 40 --t-steps 4 8 16 32 64
python EncoderBenchmarks/run_best_candidate.py --folds 5 --epochs 25 --batch-size 4
```

All three accept `--folds`, `--epochs`, `--batch-size`, `--lr`, `--seed`, `--num-workers`; for a
quick smoke test before a full run, try `--folds 3 --epochs 10`. `run_rate_coded_snn.py` also
takes `--t-steps` (timestep budgets to sweep) and `--calibration-batches`/`--percentile` (IF
threshold calibration). `run_best_candidate.py` also takes `--slice-stride` (use every Nth axial
slice -- raise it if you run out of GPU memory) and `--freeze-backbone` (train only the attention
pooling + head, not the last ResNet block).

Each run logs per-epoch/per-fold progress to the console and writes
`EncoderBenchmarks/results/<name>_<timestamp>/summary.json` (per-fold metrics, mean +/- std across
folds, and -- for `run_rate_coded_snn.py` -- the ANN vs. SNN(T) retention curve). A side-by-side
comparison table is also printed at the end of each script.

## Reading the results

All scripts report the same metric set via `MODULE.MetricsModule.compute_metrics` (reused
unmodified): accuracy, macro-F1, per-class F1, balanced accuracy, AUROC, Brier score, ECE. To
compare across scripts, look at `summary.json`'s `"summary"` block (or the printed table) for
each run and line them up by metric -- `run_cnn_vs_snn.py` already prints its two rows together,
and `run_best_candidate.py`'s single row is meant to be read alongside them.

With only ~100-150 subjects and 5-fold CV (~20-30 test subjects per fold), expect fold-to-fold
std to be large relative to the differences between architectures -- treat any single run as
indicative, not conclusive, and prefer `--repeats`-style averaging (rerun with a different
`--seed` and compare) before drawing a firm conclusion.
