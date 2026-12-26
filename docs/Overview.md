# DS-SNN-MF Overview

DS-SNN-MF classifies OASIS-3 subjects as CN, MCI or AD from structural MRI, PET, CT and clinical features. Each source is expressed as a Dempster-Shafer basic belief assignment (BBA) over Θ = {CN, MCI, AD}. The BBAs are combined with a conflict-aware rule and turned into a decision with explicit uncertainty.

Labels come from the Clinical Dementia Rating (CDR): 0 is CN, 0.5 is MCI, 1 or more is AD. CDR and MMSE are not inputs, except in contrast runs that set `LEAK_FEATURES`.

## Pipeline

1. **Sources.**
   - **MRI:** a medial-temporal crop of the registered T1, encoded by a frozen ImageNet ResNet18 over axial slices with learned attention pooling. `--mri-encoder snn` switches to the 3D spiking encoder.
   - **PET and CT:** whole volumes, each with its own 3D spiking (PLIF) encoder. Either may be missing.
   - **Clinical:** ten tabular features, four of them FreeSurfer regional volumes, scored by a frozen ensemble of six tabular classifiers. `--clinical-model mlp` switches to a jointly trained MLP.
2. **Fusion.** Each BBA is discounted by a fixed branch reliability, then combined in the order MRI, PET, CT, clinical. Dempster's rule is blended with PCR5 as the conflict mass K rises.
3. **Decision.** The full model uses the pignistic probability of the fused BBA, mixed with the clinical probabilities as K rises.
4. **Visits.** Each subject is a sequence of up to 8 visits. Per-visit BBAs are accumulated with Dempster's rule and scored against the final visit's label.

`Pipeline.md` describes each step as the code runs it. `Methodology.md` gives the formulas and leakage controls.

## Evaluation protocol

- Subject-level stratified 5-fold CV, optionally repeated (`REPEATS`, seed `SPLIT_SEED + r`). All visits of a subject stay in one split.
- Clinical scaling and imputation are fitted on the training subjects of each fold.
- `TRAIN_VISITS='all'` (default) uses full visit sequences for train, validation and test. `'last'` uses only the final visit for all three.
- Logistic regression and random forest run on the same folds, using each subject's final visit.
- Reported: accuracy, macro-F1, per-class F1, balanced accuracy, AUROC, Brier, ECE, selective accuracy at 80% coverage, mean K, gate and decision blend.
- Out-of-fold predictions are pooled and bootstrapped over subjects to give confidence intervals for the difference between the model and each baseline.

## Data in use

217 subjects and 447 MRI visits, with final-visit labels CN 113, MCI 72, AD 32. The download holds 223 subjects and 476 visits; 30 MRIs are excluded because they are unusable (see `OASIS3.md`). At the final visit, 89 subjects have a PET and 82 have a CT.

## Results so far

**All OASIS-3 results below predate the MRI exclusions.** They use 223 subjects, including the 30 unusable MRIs. Values are 5-fold means.

| Run | Accuracy | Macro-F1 | AUROC |
|---|---:|---:|---:|
| Full, SNN MRI encoder (`full_run.txt`, run 3) | 0.565 | 0.467 | 0.713 |
| Clinical only, 6 features (`ablation_runs_3.txt`) | 0.565 | 0.455 | 0.715 |
| MRI only, SNN (`ablation_runs_3.txt`) | 0.413 | 0.217 | 0.547 |
| PET only, SNN (`ablation_runs_3.txt`) | 0.304 | 0.235 | 0.463 |
| CT only, SNN (`ablation_runs_3.txt`) | 0.318 | 0.243 | 0.470 |
| Clinical only, 10 features (`runs/oasis3_clinical_20261224-211852`) | 0.605 | 0.512 | 0.758 |
| Random forest, 10 features (same run) | 0.591 | 0.526 | not reported |
| Logistic regression, 10 features (same run) | 0.569 | 0.494 | not reported |

- Fusion matched the clinical branch and did not beat it.
- The imaging-only models were at or near chance. Their training stopped after about 80 optimiser steps with every checkpoint rejected. The training schedule has since been changed; no complete imaging or full run has been recorded with it.
- Adding the four regional volumes raised clinical-only macro-F1 from 0.455 to 0.512. The bootstrap interval against the random forest still includes zero.
- In the separate MRI-only benchmark (`EncoderBenchmarks/README.md`), the pretrained 2.5D encoder reached AUROC 0.66 on 223 subjects, against 0.61 for the SNN.

OASIS-2 results are archived in `Experimental Results/oasis2/` and `oldData/`. Their hyperparameters were tuned while watching test folds, so they are optimistic. The OASIS-2 loader is no longer in the repository.

## Known limitations

- PET is rescaled per scan to [0, 1], with no SUVR reference region, and AV45 and PiB scans share one encoder.
- Branch reliabilities are fixed constants, not estimated from validation data.
- The clinical branch contains MRI-derived volumes, so "clinical only" is not free of imaging information.

## Where things live

| Topic | File |
|-------|------|
| Settings, dataset spec, excluded MRIs | `config.py` |
| OASIS-3 loader | `Oasis3Module.py` |
| Folds, scaling, datasets | `MODULE/DataModule.py` |
| Encoders | `MODULE/Imaging2p5D.py`, `MODULE/SNNModule.py` |
| Clinical models | `MODULE/ClinicalEnsemble.py`, `MODULE/ClinicalMLP.py` |
| BBA algebra | `MODULE/DSModule.py` |
| Model, visit accumulation, loss | `MODULE/FusionModule.py`, `MODULE/LongitudinalModule.py`, `MODULE/LossModule.py` |
| Training, metrics | `MODULE/TrainerModule.py`, `MODULE/MetricsModule.py` |
| CV driver and run outputs | `ExperimentModule.py`, `main.py` |
| Preprocessing, baselines, leakage demo | `OtherModules/` |
