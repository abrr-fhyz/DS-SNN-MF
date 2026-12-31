# Running on OASIS-3

`Oasis3Module.py` loads the NITRC-IR download of OASIS-3. It currently yields 217 subjects and 447 MRI visits (final-visit labels: CN 113, MCI 72, AD 32), with 94 PET and 95 CT sessions attached. If a table uses a column name the loader does not know, it raises an error listing the columns it found; add the name to the alias lists in `Oasis3Module.py`.

## Expected files

Under `data/oasis3/`:

```
OASIS3_UDSb4_cdr.csv            CDR per clinical visit            (required: labels)
OASIS3_demographics.csv         sex, education, APOE, age at entry (needed for MF, EDUC, APOE4, Age)
OASIS3_Freesurfer_output.csv    ICV, brain volume per MR session   (needed for eTIV, nWBV, ROI volumes)
OAS30001_MR_d0129/.../*T1w.nii.gz          one folder per MR session
OAS30001_AV45_d0129/.../*_pet.nii.gz       PET (AV45 / PIB / FDG); optional
OAS30001_CT_d0129/.../*_CT.nii.gz          CT; optional
```

A BIDS layout is also recognised for T1: `sub-OAS30001/ses-d0129/anat/*T1w.nii.gz`. Where a session has several runs, the first in sorted order is used; `acq-hippocampus` files are skipped because they are partial slabs. File names and globs are in `config.py` (`OASIS3_*_FILE`, `OASIS3_T1_GLOB`, `OASIS3_PET_GLOB`, `OASIS3_CT_GLOB`).

Most raw MR folders have been deleted after preprocessing to save space. The loader falls back to `processed_v5/<session>/` for those sessions, so their visits still load. Raw PET and CT folders must stay on disk: the loader finds PET and CT sessions only through them.

## Excluded MRIs

`cfg.OASIS3_EXCLUDED_MRI` lists 30 MRI sessions that the loader skips. They came out of registration misaligned (correlation with the median processed MRI below 0.8) or are partial hippocampal slabs (three of them). Their raw scans had been deleted and could not be downloaded again, so they cannot be reprocessed. Scores and file names are in `data/registration_qc_details.csv`.

Effect of the exclusion:

- Six subjects are lost because that MRI was their only visit: OAS30159, OAS30546, OAS30655, OAS31053, OAS31306, OAS31416.
- Two subjects get a different target because their final visit changed: OAS30318 (MCI to CN) and OAS30990 (AD to MCI).
- A PET or CT that was attached to an excluded MRI moves to another MRI of the same subject if one is within 365 days. Otherwise it is not used.
- OAS30194 has more than 8 visits, so an older scan (`OAS30194_MR_d5837`) moves into its last 8.

To restore a session, download its raw T1, move its old `processed_v5/<session>` folder away, delete its id from the list, and run the preprocessing again.

## Column aliases

Matching is case-insensitive and ignores spaces and punctuation.

| Meaning | Accepted names |
|---------|----------------|
| Subject id | `OASISID`, `Subject`, `SubjectID`, `Subject_ID` |
| Total CDR | `CDRTOT`, `cdr`, `CDR` |
| Days since entry (CDR sheet) | `days_to_visit`; otherwise parsed from `OASIS_session_label` / `session_label` / `Session` |
| Age at visit (CDR sheet) | `age at visit`, `age_at_visit`, `AgeAtVisit` |
| Sex | `M/F`, `Sex`, `Gender`, `MF` (numeric `GENDER`: 1 = male, 2 = female) |
| Education | `Education`, `EDUC`, `YearsEducation` |
| APOE genotype | `APOE`, `APOE_genotype`, `apoe` |
| Age at entry | `AgeatEntry`, `age_at_entry`, `AgeEntry` |
| MR session (FreeSurfer) | `MR ID`, `MR_session`, `MR_ID`, `Session`, `session_label`, `FS_FSDATA_ID` |
| Intracranial volume | `IntraCranialVol`, `ICV`, `eTIV` |
| Brain volume | `BrainSegVol`, `BrainSegVolume`; otherwise `TotalGrayVol + CorticalWhiteMatterVol` (the released table has no `BrainSegVol`) |

## How scans become labelled visits

- Session ids look like `OAS30001_MR_d0129`; the number is days since study entry.
- Each MR session is paired with the CDR visit nearest in days. Pairs further apart than `cfg.MAX_CDR_GAP_DAYS` (365 by default; our choice, not an OASIS rule) are dropped. Tighten it for cleaner labels at the cost of fewer visits.
- The nearest PET and nearest CT within the same 365-day window of the MR day are attached to that visit. Mixed tracers share one PET encoder. A visit with no PET or CT still enters the dataset; fusion uses a vacuous mass for the missing source.
- Age at scan is `AgeatEntry + day/365.25` when demographics are present, otherwise it is taken from the CDR sheet and shifted by the day offset.
- `eTIV` is the FreeSurfer intracranial volume and `nWBV` is brain volume / ICV, where brain volume is `BrainSegVol` or, in the released table, `TotalGrayVol + CorticalWhiteMatterVol`.
- Subjects keep their last `max_visits` (8) paired visits.

## Features

`cfg.DATASETS['oasis3']['clinical_cols']` defaults to `Age, EDUC, MF, eTIV, nWBV, APOE4` plus four FreeSurfer ROI volumes: `Hippocampus, Amygdala, Entorhinal, InfLatVent` (left + right, divided by intracranial volume). The clinical branch therefore contains MRI-derived measurements; say so when reporting a clinical-only ablation. `SES` and `ASF` do not exist in OASIS-3. CDR and MMSE must stay out of the inputs.

## Steps

```bash
python -m OtherModules.mri_preprocess        # MRI, then PET, then CT; finished sessions are skipped
python main.py                               # full model, 5-fold CV
```

MRI must be processed before PET and CT, because PET and CT are registered to their paired MRI's `t1.nii.gz`. A PET or CT is redone automatically when its paired MRI session changes. `--modality mri|pet|ct` runs one modality.

`--force` redoes finished sessions. It skips MRIs whose raw scan was deleted, since only the processed copy is left.

Registration is rigid, then affine, with mutual information. MRI and PET are scored inside a foreground mask. CT is scored on the whole image, because the masked score can push the head off the grid. Check a few outputs in `processed_v5/<session>/` by eye after processing; a run that reports `ok` can still be misaligned.

Keep `--chunk 1` on an 8 GB GPU: HD-BET v2 hardcodes four nnU-Net preprocess workers, and a folder of several T1s is what raises “Background workers died”. `_locate` in `mri_preprocess.py` handles the output names of HD-BET v1 and v2.

## Training choices

`cfg.TRAIN_VISITS` is `'all'`: train, validation and test all use full visit sequences, accumulated with Dempster's rule and scored on the final-visit label. `--train-visits last` uses only each subject's final visit for all three. Splits are subject-level either way. `--ablation` is `full` or a plus-separated subset of `mri`, `pet`, `ct`, `clinical`. Imaging ablations with no clinical source train a softmax classifier on the encoder features; see `docs/Pipeline.md`.

## Tuning discipline

The Dempster-Shafer settings started from OASIS-2 values that were tuned while watching test folds. On OASIS-3, tune only on validation splits, then run the test CV once and report it with the baseline rows and bootstrap CIs from `summary.json`.
