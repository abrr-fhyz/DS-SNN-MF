# What the code actually does

This note describes the system that `python main.py` runs. It follows the code in `config.py`, `MODULE/DSModule.py`, `MODULE/FusionModule.py`, and `MODULE/LossModule.py`. Older write-ups in `Methodology.md` and `DS_SNN_ConferencePaper.md` describe an earlier design.

The running model has four sources:

1. One medial-temporal crop of a registered T1 MRI. Default `MRI_ENCODER='pretrained_2p5d'`: ImageNet-pretrained ResNet18 run on axial slices of the crop, pooled with learned attention into a feature vector (then the same evidential head as before). `MRI_ENCODER='snn'` keeps the original 3D PLIF SNN. Switch with `--mri-encoder`.
2. A whole-volume PET (AV45 / PIB / FDG share one encoder), encoded by a 3D spiking network (always SNN; not affected by `MRI_ENCODER`).
3. A whole-volume CT, encoded by a third 3D spiking network (always SNN).
4. A short clinical table. Default `CLINICAL_MODEL='ensemble'`: LightGBM, XGBoost, CatBoost, random forest, extra trees and an RBF-SVM, fit once per fold on train visits, then frozen. `CLINICAL_MODEL='mlp'` is the old jointly-trained MLP. Clinical-only ablation reports the ensemble probabilities.

Each present source becomes a Dempster–Shafer belief assignment over {CN, MCI, AD}. They are fused in order MRI → PET → CT → clinical. A missing PET or CT does not drop the visit: that encoder is skipped and a vacuous assignment (Dempster identity) is used instead. Extra MRI boxes (`whole`, `hippocampus`, `ventricles`, `amygdala`) stay commented out in `config.py`.

Default settings this note assumes: `ABLATION='full'`, `CONFLICT_RULE='pcr5'`, dataset OASIS-3. Ablations are `full` or a plus-separated subset of `mri`, `pet`, `ct`, `clinical`. Default `ABLATION` in `config.py` is `clinical` so a first run needs no processed volumes.

## Pipeline

```mermaid
flowchart LR
  t1[T1 volume 96 cubed] --> crop[MTL crop resized to 64 cubed]
  crop --> mriEnc[MRI encoder 2p5D or SNN]
  mriEnc --> mriBba[MRI belief assignment]
  petVol[PET volume 96 cubed] --> snnPet[SNN PET]
  snnPet --> petBba[PET belief assignment]
  ctVol[CT volume 96 cubed] --> snnCt[SNN CT]
  snnCt --> ctBba[CT belief assignment]
  table[Clinical table] --> clin[MLP or tabular ensemble]
  clin --> clinBba[Clinical belief assignment]
  mriBba --> disc[Shafer discount]
  petBba --> disc
  ctBba --> disc
  clinBba --> disc
  disc --> gate[Dempster blended with PCR5]
  gate --> betp[Pignistic probability]
  clin --> aux[Clinical softmax]
  betp --> decision[Conflict-dependent mix]
  aux --> decision
```

1. **Load visits.** OASIS-3 joins the CDR sheet, demographics, FreeSurfer volumes, and one T1 per session (`Oasis3Module.py`). The nearest PET and CT within 365 days of that MR day are attached; they may be missing. A visit with no T1 path or no usable CDR is dropped.
2. **Label.** CDR 0 is CN (0). CDR 0.5 is MCI (1). Any other finite CDR is AD (2). CDR and MMSE are labels only.
3. **Split.** Subjects are stratified by the last kept visit's label. Clinical mean, standard deviation, and NaN fill are fit on the training subjects only.
4. **Train/val/test samples.** `train_visits='last'` (default): one last-visit sample per subject for train, val, and primary test alike. `train_visits='all'`: train, val, **and** primary test all use each subject's full visit sequence; per-visit fused BBAs are Dempster-accumulated (`forward_sequence`) and the loss/metrics use the final-visit label — checkpoint selection and the reported test numbers are computed the same way training is, with no cross-sectional/sequence mismatch.
5. **Forward.** `DSSNMMF.forward` encodes every active source that is present on the visit, fuses them, and returns `decision`.
6. **Test.** Metrics use `decision`. A missing clinical number is replaced by the training mean. Missing PET or CT uses a vacuous belief assignment.

## Sources

MRI is off when `mri` is not in the ablation. The T1 file still has to exist so the visit is kept. PET and CT encoders are separate SNNs on a whole-volume 64³ resize. A 4D PET series is collapsed to the mean of its last third of frames at preprocess time. CT is not skull-stripped.

Clinical columns: Age, EDUC, MF, eTIV, nWBV. Off when clinical is not in the ablation.

An ablation with no clinical source does not decide by pignistic probability. A linear head on the encoder features is trained with softmax cross-entropy, and that softmax is the decision. The reported belief assignment is `proba_to_bba` of those probabilities. A PET-only or CT-only loss skips visits that have no scan. Those runs train the encoder from epoch 1 at `STANDALONE_IMAGING_LR` (3e-4), with dropout 0.10, focal gamma 1, and no loss class weights. The weighted sampler still oversamples MCI and AD.

When clinical is in the model, the decision stays the conflict-dependent mix of fused BetP and the clinical softmax. Imaging encoders can be frozen for `FREEZE_ENCODER_EPOCHS` and then train at `LEARNING_RATE` (5e-5). If the checkpoint gate rejects every epoch, the trainer writes the weights with the best validation macro-F1 instead of the final epoch.

Evidence caps: MRI/PET/CT scale 0.5, cap 9 in the full model and 18 standalone. Clinical cap 18. Reliabilities: `mtl` 0.90, PET 0.90, CT 0.80, clinical 1.0. A sample is discounted only when two or more sources are actually present.

## Running

Training reads `data/oasis3/processed_v5/<session>/tensor_96x96x96.pt` for MRI, PET and CT session ids.

```bash
python -m OtherModules.mri_preprocess --modality mri --limit 1 --chunk 1 --workers 1 --force
python main.py --folds 2 --single-split
python main.py --ablation mri+pet+clinical
python main.py --clinical-model mlp
```

`--ablation clinical` skips volume reads and still requires the T1 paths and the three tables, because visits without a T1 are dropped.
