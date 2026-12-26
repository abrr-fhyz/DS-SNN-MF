# What the code actually does

This note describes the system that `python main.py` runs. It follows the code in `config.py`, `MODULE/DSModule.py`, `MODULE/FusionModule.py`, `MODULE/LongitudinalModule.py` and `MODULE/LossModule.py`. Formulas are in `Methodology.md`. The files in `oldData/` describe the earlier OASIS-2 design.

The running model has four sources:

1. One medial-temporal crop of a registered T1 MRI. Default `MRI_ENCODER='pretrained_2p5d'`: frozen ImageNet-pretrained ResNet18 run on axial slices of the crop, pooled with learned attention into a feature vector, followed by an evidential head. `MRI_ENCODER='snn'` uses a 3D PLIF SNN instead. Switch with `--mri-encoder`.
2. A whole-volume PET (AV45 / PIB / FDG share one encoder), encoded by a 3D spiking network (always SNN; not affected by `MRI_ENCODER`).
3. A whole-volume CT, encoded by a third 3D spiking network (always SNN).
4. A short clinical table. Default `CLINICAL_MODEL='ensemble'`: LightGBM, XGBoost, CatBoost, random forest, extra trees and an RBF-SVM, fit once per fold on train visits, then frozen. `CLINICAL_MODEL='mlp'` is a jointly trained MLP.

Each present source becomes a Dempster–Shafer belief assignment over {CN, MCI, AD}. They are fused in order MRI → PET → CT → clinical. A missing PET or CT does not drop the visit: that encoder is skipped and a vacuous assignment (Dempster identity) is used instead. Other MRI boxes (`whole`, `hippocampus`, `ventricles`, `amygdala`) are commented out in `config.py`.

Defaults: `ABLATION='full'`, `CONFLICT_RULE='pcr5'`, `TRAIN_VISITS='all'`, dataset OASIS-3. Ablations are `full` or a plus-separated subset of `mri`, `pet`, `ct`, `clinical`.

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
  gate --> acc[Dempster accumulation over visits]
  acc --> betp[Pignistic probability]
  clin --> aux[Clinical probabilities, last visit]
  betp --> decision[Conflict-dependent mix]
  aux --> decision
```

1. **Load visits.** OASIS-3 joins the CDR sheet, demographics, FreeSurfer volumes, and one T1 per session (`Oasis3Module.py`). The nearest PET and CT within 365 days of that MR day are attached; they may be missing. A visit with no T1, no CDR within 365 days, or an MRI listed in `OASIS3_EXCLUDED_MRI` is dropped. This leaves 217 subjects and 447 visits.
2. **Label.** CDR 0 is CN (0). CDR 0.5 is MCI (1). Any other finite CDR is AD (2). CDR is used only for the label, and MMSE is not used, unless `LEAK_FEATURES` is set for a contrast run.
3. **Split.** Subjects are stratified by the last kept visit's label. Clinical mean, standard deviation, and NaN fill are fit on the training subjects only.
4. **Train/val/test samples.** `train_visits='last'`: one last-visit sample per subject for train, val, and primary test alike. `train_visits='all'`: train, val, **and** primary test all use each subject's full visit sequence; per-visit fused BBAs are Dempster-accumulated (`forward_sequence`) and the loss/metrics use the final-visit label.
5. **Forward.** `DSSNMMF.forward` encodes every active source that is present on the visit and fuses them. In `all` mode, `forward_sequence` accumulates the visits and forms the final `decision` from the accumulated belief.
6. **Test.** Metrics use `decision`. A missing clinical number is replaced by the training mean. Missing PET or CT uses a vacuous belief assignment.

## Sources

MRI is off when `mri` is not in the ablation. The visit list is still built from MRI sessions, raw or processed. PET and CT encoders are separate SNNs on a whole-volume 64³ resize. A 4D PET series is collapsed to the mean of its last third of frames at preprocess time. CT is not skull-stripped.

Clinical columns: Age, EDUC, MF, eTIV, nWBV, APOE4, and ICV-normalised hippocampus, amygdala, entorhinal and inferior-lateral-ventricle volumes. Off when clinical is not in the ablation.

An ablation with no clinical source has no evidential head in its decision. A linear head on the encoder features gives a softmax, which `proba_to_bba` turns into the visit's belief assignment. In `last` mode the softmax is the decision. In `all` mode the decision is the pignistic probability of those assignments accumulated over visits. Clinical-only runs work the same way with the ensemble probabilities. PET-only and CT-only runs drop visits and subjects that have no scan, so their N is smaller. Those runs train the encoder from epoch 1 at `STANDALONE_IMAGING_LR` (3e-4), with dropout 0.10, focal gamma 1, and no loss class weights. The weighted sampler still oversamples MCI and AD.

In the full model, the decision is the conflict-dependent mix of fused BetP and the clinical probabilities. Ablations that combine clinical with imaging use BetP alone (`ABLATION_PURE_DECISION`). With the frozen ensemble, the auxiliary loss is applied to the fused imaging-only BetP, and imaging trains with the imaging-only schedule above. With the MLP, imaging encoders are frozen for the first 5 epochs (`FREEZE_ENCODER_EPOCHS`) and then train at `LEARNING_RATE` (5e-5). If the checkpoint gate rejects every epoch, the trainer writes the weights with the best validation macro-F1 instead of the final epoch.

Evidence caps: MRI/PET/CT scale 0.5, cap 9 when combined with other sources and 18 as the only source. Clinical cap 18. Reliabilities: `mtl` 0.90, PET 0.90, CT 0.80, clinical 1.0. A sample is discounted only when two or more sources are actually present.

## Running

Training reads `data/oasis3/processed_v5/<session>/tensor_96x96x96.pt` for MRI, PET and CT session ids.

```bash
python -m OtherModules.mri_preprocess          # processes only what is missing
python main.py                                 # full model, 5-fold CV
python main.py --single-split                  # one split, quick check
python main.py --ablation mri+pet+clinical
python main.py --clinical-model mlp
```

`--ablation clinical` reads no volumes, but still needs the MRI sessions and the three tables to build the visit list.
