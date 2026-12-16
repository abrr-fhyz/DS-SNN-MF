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

## Results

### The result are from runs with 150 items and then 223 items. Each section presents the two one after the other.


```
  === CNN vs SNN comparison (test-set means over folds) ===
INFO | model                                acc    macro_f1     bal_acc       auroc       brier         ece   sec/epoch
INFO | snn_current                       0.4790      0.2554      0.3389      0.5041      0.6643      0.1101        4.05
INFO | cnn_plain                         0.4957      0.3039      0.3660      0.5913      0.6633      0.1318        1.32
  === CNN vs SNN comparison (test-set means over folds) ===
INFO | model                                acc    macro_f1     bal_acc       auroc       brier         ece   sec/epoch
INFO | snn_current                       0.5113      0.2849      0.3627      0.6095      0.6515      0.1447        5.51
INFO | cnn_plain                         0.4130      0.3302      0.3934      0.6049      0.6754      0.0620        2.17
```
```
  === ANN vs rate-coded SNN(T) (test-set means over folds) ===
INFO | model                acc  macro_f1   bal_acc     auroc
INFO | ANN               0.5127    0.3156    0.3698    0.5940
INFO | SNN T=4           0.3010    0.1961    0.3611    0.5862
INFO | SNN T=8           0.2850    0.1393    0.3333    0.5163
INFO | SNN T=16          0.2850    0.1393    0.3333    0.4075
INFO | SNN T=32          0.2850    0.1393    0.3333    0.5161
INFO | SNN T=64          0.3410    0.1630    0.3278    0.5037
  === ANN vs rate-coded SNN(T) (test-set means over folds) ===
INFO | model                acc  macro_f1   bal_acc     auroc
INFO | ANN               0.4797    0.2855    0.3499    0.6222
INFO | SNN T=4           0.3630    0.1709    0.3275    0.5061
INFO | SNN T=8           0.3037    0.1558    0.3164    0.4867
INFO | SNN T=16          0.2992    0.1447    0.3333    0.5395
INFO | SNN T=32          0.3036    0.1510    0.3362    0.5486
INFO | SNN T=64          0.3081    0.1619    0.3341    0.5565
```
```
  === Pretrained 2.5D result (compare against run_cnn_vs_snn.py's rows) ===
INFO | model                                acc    macro_f1     bal_acc       auroc       brier         ece   sec/epoch
INFO | pretrained_2p5d                   0.6023      0.5123      0.5276      0.7018      0.6010      0.1967        3.63
  === Pretrained 2.5D result (compare against run_cnn_vs_snn.py's rows) ===
INFO | model                                acc    macro_f1     bal_acc       auroc       brier         ece   sec/epoch
INFO | pretrained_2p5d                   0.5020      0.4304      0.4527      0.6602      0.7013      0.2711        5.51
```
