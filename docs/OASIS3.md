# Running on OASIS-3

The OASIS-3 loader (`Oasis3Module.py`) was written to the standard NITRC-IR download layout without access to the data. Column names and file layout are therefore assumptions. A wrong name raises an error that lists the columns actually present; fix it by editing the alias lists in `Oasis3Module.py` or the file names in `config.py`.

## Expected files

Under `data/oasis3/`:

```
OASIS3_UDSb4_cdr.csv            CDR per clinical visit            (required: labels)
OASIS3_demographics.csv         sex, education, APOE, age at entry (needed for MF, EDUC, APOE4, Age)
OASIS3_Freesurfer_output.csv    ICV, brain volume per MR session   (needed for eTIV, nWBV)
OAS30001_MR_d0129/.../*T1w.nii.gz          one folder per MR session
OAS30001_AV45_d0129/.../*_pet.nii.gz       PET (AV45 / PIB / FDG); optional
OAS30001_CT_d0129/.../*_CT.nii.gz          CT; optional
```

A BIDS layout is also recognised for T1: `sub-OAS30001/ses-d0129/anat/*T1w.nii.gz`. Where a session has several runs, the first in sorted order is used. File names and globs are in `config.py` (`OASIS3_*_FILE`, `OASIS3_T1_GLOB`, `OASIS3_PET_GLOB`, `OASIS3_CT_GLOB`).

After MRI preprocess, raw MR folders may be deleted to save space: the loader falls back to `processed_v5/<session>/tensor_*.pt` (preferring that session's `t1.nii.gz` as the path placeholder) so visits and PET/CT attachment still work. Raw PET/CT are still required until those modalities are preprocessed.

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
- Each MR session is paired with the CDR visit nearest in days. Pairs further apart than `cfg.MAX_CDR_GAP_DAYS` (default 365, a chosen assumption, not from OASIS documentation) are dropped. Tighten it for cleaner labels at the cost of fewer visits.
- The nearest PET and nearest CT within the same 365-day window of the MR day are attached to that visit. Mixed tracers share one PET encoder. A visit with no PET or CT still enters the dataset; fusion uses a vacuous mass for the missing source.
- Age at scan is `AgeatEntry + day/365.25` when demographics are present, otherwise it is taken from the CDR sheet and shifted by the day offset.
- `eTIV` is the FreeSurfer intracranial volume and `nWBV` is brain volume / ICV, where brain volume is `BrainSegVol` or, in the released table, `TotalGrayVol + CorticalWhiteMatterVol`.
- Subjects keep their last `max_visits` (8) paired visits.

## Features

`cfg.DATASETS['oasis3']['clinical_cols']` defaults to `Age, EDUC, MF, eTIV, nWBV`. `APOE4` (allele count) is also supported; add it to the tuple to use it. `SES` and `ASF` do not exist in OASIS-3. CDR and MMSE must stay out of the inputs.

## Steps

```bash
python -m OtherModules.mri_preprocess --modality mri --limit 1 --chunk 1 --workers 1 --force
python -m OtherModules.mri_preprocess --chunk 1 --workers 1
python main.py --ablation full
```

Check the smoke test output (`data/oasis3/processed_v5/<session>/t1.nii.gz`) visually before processing everything. Keep `--chunk 1` on an 8 GB GPU: HD-BET v2 hardcodes four nnU-Net preprocess workers, and a folder of several T1s is what raises “Background workers died”. HD-BET expects output files named after the inputs; if your version names them differently, `_locate` in `mri_preprocess.py` is the place to adjust.

## Training choices

OASIS-3 defaults to `train_visits='last'`: one sample per subject for train, val, and test, and splits stay subject-level. `--train-visits all` makes train, val, **and** test all full visit sequences (Dempster accumulation, final-visit label) — val checkpoint selection and the primary test metrics use the same `forward_sequence` path as training. `--ablation` is `full` or a plus-separated subset of `mri`, `pet`, `ct`, `clinical`. Imaging ablations with no clinical source train a classifier on the encoder rather than deciding by BetP; see `docs/Pipeline.md`.

## Tuning discipline

The OASIS-2 hyperparameters were tuned on test folds and should not be carried over as a result. On OASIS-3, tune only on validation splits (or a separate subject hold-out), then run the test CV once and report it with the baseline rows and bootstrap CIs from `summary.json`.
