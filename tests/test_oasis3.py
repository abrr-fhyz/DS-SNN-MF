"""OASIS-3 loader on a miniature fake download."""
import pandas as pd
import pytest

from config import DatasetSpec, cfg
from Oasis3Module import (days_from_label, index_ct_sessions, index_mri_sessions, index_pet_sessions,
                          load_sequences, session_id)

COLS = ('Age', 'EDUC', 'MF', 'eTIV', 'nWBV', 'APOE4')


def spec(root, cols=COLS, max_visits=8):
    return DatasetSpec(name='oasis3', root=root, clinical_cols=tuple(cols), max_visits=max_visits,
                       train_visits='all')


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')


@pytest.fixture
def root(tmp_path):
    # OAS30001: 4 scans, CDR on days 0 / 480 / 1000; the day-2000 scan has no CDR within a year.
    for day in (100, 500, 1000, 2000):
        touch(tmp_path / f"OAS30001_MR_d{day:04d}" / "anat1" / f"sub-OAS30001_ses-d{day:04d}_run-02_T1w.nii.gz")
        touch(tmp_path / f"OAS30001_MR_d{day:04d}" / "anat1" / f"sub-OAS30001_ses-d{day:04d}_run-01_T1w.nii.gz")
    # OAS30002 in BIDS layout; OAS30003 has scans but no CDR rows.
    touch(tmp_path / "sub-OAS30002" / "ses-d0050" / "anat" / "sub-OAS30002_ses-d0050_T1w.nii.gz")
    touch(tmp_path / "OAS30003_MR_d0010" / "scan" / "sub-OAS30003_ses-d0010_T1w.nii.gz")

    pd.DataFrame({
        'OASISID': ['OAS30001'] * 3 + ['OAS30002'],
        'OASIS_session_label': ['OAS30001_UDSb4_d0000', 'OAS30001_UDSb4_d0480', 'OAS30001_UDSb4_d1000',
                                'OAS30002_UDSb4_d0060'],
        'days_to_visit': [0, 480, 1000, 60],
        'age at visit': [70.0, 71.3, 72.7, 80.1],
        'CDRTOT': [0.0, 0.5, 1.0, 0.5],
    }).to_csv(tmp_path / cfg.OASIS3_CDR_FILE, index=False)
    pd.DataFrame({
        'OASISID': ['OAS30001', 'OAS30002', 'OAS30003'], 'M/F': ['M', 'F', 'F'],
        'Education': [16, 12, 14], 'APOE': ['34', '33', '44'], 'AgeatEntry': [69.5, 79.9, 60.0],
    }).to_csv(tmp_path / cfg.OASIS3_DEMOGRAPHICS_FILE, index=False)
    pd.DataFrame({
        'FS_FSDATA_ID': ['OAS30001_MR_d0100_Freesurfer6', 'OAS30001_MR_d0500_Freesurfer6'],
        'IntraCranialVol': [1500000.0, 1500000.0], 'BrainSegVol': [1050000.0, 1020000.0],
    }).to_csv(tmp_path / cfg.OASIS3_FREESURFER_FILE, index=False)
    return tmp_path


def test_id_helpers():
    assert session_id('OAS30001_MR_d129_Freesurfer') == 'OAS30001_MR_d0129'
    assert session_id('nothing') is None
    assert days_from_label('OAS30001_UDSb4_d0480') == 480.0
    assert days_from_label('OAS30001') != days_from_label('OAS30001')


def test_scan_index_handles_both_layouts_and_prefers_run01(root):
    scans = index_mri_sessions(root)
    assert set(scans) == {'OAS30001_MR_d0100', 'OAS30001_MR_d0500', 'OAS30001_MR_d1000', 'OAS30001_MR_d2000',
                          'OAS30002_MR_d0050', 'OAS30003_MR_d0010'}
    assert 'run-01' in scans['OAS30001_MR_d0100']


def test_visits_labels_and_features(root):
    seqs = {s[0]['subject_id']: s for s in load_sequences(spec(root))}
    assert set(seqs) == {'OAS30001', 'OAS30002'}               # OAS30003 has no CDR
    a = seqs['OAS30001']
    assert [v['label'] for v in a] == [0, 1, 2]                 # day-2000 scan dropped (CDR gap > 365)
    assert [v['mri_id'] for v in a] == ['OAS30001_MR_d0100', 'OAS30001_MR_d0500', 'OAS30001_MR_d1000']
    assert [v['visit_number'] for v in a] == [1, 2, 3]
    age, educ, mf, etiv, nwbv, apoe4 = a[0]['clinical_raw']
    assert age == pytest.approx(69.5 + 100 / 365.25, abs=1e-3)
    assert (educ, mf, etiv, apoe4) == (16, 1, 1500000.0, 1)
    assert nwbv == pytest.approx(0.7)
    assert a[2]['clinical_raw'][3] != a[2]['clinical_raw'][3]   # no FreeSurfer row → NaN, imputed later
    assert seqs['OAS30002'][0]['clinical_raw'][2] == 0          # BIDS subject, female


def test_release_tables_gender_codes_and_brain_volume_fallback(root):
    pd.DataFrame({
        'OASISID': ['OAS30001', 'OAS30002'], 'GENDER': [1, 2], 'EDUC': [16, 12], 'AgeatEntry': [69.5, 79.9],
    }).to_csv(root / cfg.OASIS3_DEMOGRAPHICS_FILE, index=False)
    pd.DataFrame({
        'MR_session': ['OAS30001_MR_d0100'], 'IntraCranialVol': [1500000.0],
        'TotalGrayVol': [600000.0], 'CorticalWhiteMatterVol': [450000.0],
    }).to_csv(root / cfg.OASIS3_FREESURFER_FILE, index=False)
    seqs = {s[0]['subject_id']: s for s in load_sequences(spec(root, cols=('MF', 'nWBV')))}
    assert seqs['OAS30001'][0]['clinical_raw'][0] == 1
    assert seqs['OAS30002'][0]['clinical_raw'][0] == 0
    assert seqs['OAS30001'][0]['clinical_raw'][1] == pytest.approx(0.7)


def test_pet_ct_attach_within_gap_and_skip_beyond(root):
    touch(root / "OAS30001_AV45_d0120" / "pet1" / "sub-OAS30001_ses-d0120_acq-AV45_pet.nii.gz")
    touch(root / "OAS30001_CT_d0480" / "CT1" / "sub-OAS30001_sess-d0480_CT.nii.gz")
    touch(root / "OAS30001_PIB_d2500" / "pet1" / "sub-OAS30001_ses-d2500_acq-PIB_pet.nii.gz")
    pets = index_pet_sessions(root)
    cts = index_ct_sessions(root)
    assert 'OAS30001_AV45_d0120' in pets and 'OAS30001_PIB_d2500' in pets
    assert 'OAS30001_CT_d0480' in cts
    a = next(s for s in load_sequences(spec(root)) if s[0]['subject_id'] == 'OAS30001')
    assert a[0]['pet_id'] == 'OAS30001_AV45_d0120' and a[0]['ct_id'] is None
    assert a[1]['ct_id'] == 'OAS30001_CT_d0480' and a[1]['pet_id'] is None
    assert a[2]['pet_id'] is None and a[2]['ct_id'] is None


def test_processed_only_mri_indexes_and_attaches_pet(tmp_path):
    """Raw MR deleted after preprocess: visits still build from processed_v5 and attach raw PET."""
    proc = tmp_path / cfg.PROCESSED_SUBDIR / "OAS30001_MR_d0100"
    proc.mkdir(parents=True)
    (proc / "tensor_96x96x96.pt").write_bytes(b'')
    (proc / "t1.nii.gz").write_bytes(b'')
    touch(tmp_path / "OAS30001_AV45_d0120" / "pet1" / "sub-OAS30001_ses-d0120_acq-AV45_pet.nii.gz")
    # A processed PET dir must not be indexed as raw.
    fake_pet = tmp_path / cfg.PROCESSED_SUBDIR / "OAS30001_AV45_d0999"
    fake_pet.mkdir(parents=True)
    (fake_pet / "pet.nii.gz").write_bytes(b'')

    pd.DataFrame({
        'OASISID': ['OAS30001'], 'OASIS_session_label': ['OAS30001_UDSb4_d0100'],
        'days_to_visit': [100], 'age at visit': [70.0], 'CDRTOT': [0.0],
    }).to_csv(tmp_path / cfg.OASIS3_CDR_FILE, index=False)
    pd.DataFrame({
        'OASISID': ['OAS30001'], 'M/F': ['M'], 'Education': [16], 'APOE': ['33'], 'AgeatEntry': [69.5],
    }).to_csv(tmp_path / cfg.OASIS3_DEMOGRAPHICS_FILE, index=False)

    scans = index_mri_sessions(tmp_path)
    assert scans == {'OAS30001_MR_d0100': str(proc / "t1.nii.gz")}
    assert index_pet_sessions(tmp_path) == {
        'OAS30001_AV45_d0120': str(
            tmp_path / "OAS30001_AV45_d0120" / "pet1" / "sub-OAS30001_ses-d0120_acq-AV45_pet.nii.gz"),
    }

    seqs = load_sequences(spec(tmp_path, cols=('Age', 'MF')))
    assert len(seqs) == 1 and seqs[0][0]['mri_id'] == 'OAS30001_MR_d0100'
    assert seqs[0][0]['pet_id'] == 'OAS30001_AV45_d0120'
    assert seqs[0][0]['pet_path'] is not None


def test_raw_mri_preferred_over_processed(tmp_path):
    touch(tmp_path / "OAS30001_MR_d0100" / "anat1" / "sub-OAS30001_ses-d0100_T1w.nii.gz")
    proc = tmp_path / cfg.PROCESSED_SUBDIR / "OAS30001_MR_d0100"
    proc.mkdir(parents=True)
    (proc / "tensor_96x96x96.pt").write_bytes(b'')
    (proc / "t1.nii.gz").write_bytes(b'')
    scans = index_mri_sessions(tmp_path)
    assert 'run' in scans['OAS30001_MR_d0100'] or 'T1w' in scans['OAS30001_MR_d0100']
    assert cfg.PROCESSED_SUBDIR not in scans['OAS30001_MR_d0100']


def test_keeps_latest_visits(root):
    seqs = {s[0]['subject_id']: s for s in load_sequences(spec(root, max_visits=2))}
    assert [v['mri_id'] for v in seqs['OAS30001']] == ['OAS30001_MR_d0500', 'OAS30001_MR_d1000']
    assert seqs['OAS30001'][-1]['label'] == 2


def test_gap_limit_is_configurable(root, monkeypatch):
    monkeypatch.setattr(cfg, 'MAX_CDR_GAP_DAYS', 1100)
    a = next(s for s in load_sequences(spec(root)) if s[0]['subject_id'] == 'OAS30001')
    assert len(a) == 4 and a[-1]['label'] == 2


def test_age_falls_back_to_cdr_sheet_without_demographics(root):
    (root / cfg.OASIS3_DEMOGRAPHICS_FILE).unlink()
    a = next(s for s in load_sequences(spec(root, cols=('Age',))) if s[0]['subject_id'] == 'OAS30001')
    assert a[0]['clinical_raw'][0] == pytest.approx(70.0 + 100 / 365.25, abs=1e-3)


def test_errors_are_explicit(root):
    with pytest.raises(ValueError, match='unsupported'):
        load_sequences(spec(root, cols=('Age', 'SES')))
    pd.read_csv(root / cfg.OASIS3_CDR_FILE).drop(columns='CDRTOT').to_csv(root / cfg.OASIS3_CDR_FILE, index=False)
    with pytest.raises(KeyError, match='found'):
        load_sequences(spec(root))
    with pytest.raises(FileNotFoundError):
        load_sequences(spec(root / 'missing'))


def test_hippocampal_slab_is_never_picked_as_t1(root):
    folder = root / 'OAS30001_MR_d0100' / 'anat1'
    touch(folder / 'sub-OAS30001_ses-d0100_acq-hippocampus_T1w.nii.gz')
    assert 'run-01' in index_mri_sessions(root)['OAS30001_MR_d0100']


def test_roi_volumes_are_summed_and_icv_normalised(root):
    pd.DataFrame({'MR_session': ['OAS30001_MR_d0100'], 'IntraCranialVol': [1000.0], 'BrainSegVol': [700.0],
                  'Left-Hippocampus_volume': [2.0], 'Right-Hippocampus_volume': [3.0],
                  }).to_csv(root / cfg.OASIS3_FREESURFER_FILE, index=False)
    seqs = {s[0]['subject_id']: s for s in load_sequences(spec(root, ('Hippocampus',)))}
    assert seqs['OAS30001'][0]['clinical_raw'][0] == pytest.approx(0.005)


def test_excluded_mri_is_skipped_and_its_ct_moves_to_a_kept_visit(root, monkeypatch):
    touch(root / "OAS30001_CT_d0400" / "CT1" / "sub-OAS30001_sess-d0400_CT.nii.gz")
    assert load_sequences(spec(root))[0][1]['ct_id'] == 'OAS30001_CT_d0400'
    monkeypatch.setattr(cfg, 'OASIS3_EXCLUDED_MRI', ('OAS30001_MR_d0500', 'OAS30002_MR_d0050'))
    seqs = load_sequences(spec(root))
    assert [[v['mri_id'] for v in s] for s in seqs] == [['OAS30001_MR_d0100', 'OAS30001_MR_d1000']]
    assert seqs[0][0]['ct_id'] == 'OAS30001_CT_d0400'


def test_leak_features_are_opt_in_and_use_the_paired_cdr_row(root, monkeypatch):
    assert not {'CDR', 'MMSE'} & set(cfg.CLINICAL_COLS)          # off by default
    base = cfg.CLINICAL_COLS
    monkeypatch.setattr(cfg, 'LEAK_FEATURES', ('CDR', 'MMSE'))
    assert cfg.CLINICAL_COLS == (*base, 'CDR', 'MMSE')
    with pytest.raises(KeyError, match='MMSE'):
        load_sequences(spec(root, cols=('MMSE',)))                # sheet without an MMSE column
    table = pd.read_csv(root / cfg.OASIS3_CDR_FILE)
    table['MMSE'] = [29, 25, 18, 24]
    table.to_csv(root / cfg.OASIS3_CDR_FILE, index=False)
    visits = next(s for s in load_sequences(spec(root, cols=('CDR', 'MMSE'))) if s[0]['subject_id'] == 'OAS30001')
    assert [list(v['clinical_raw']) for v in visits] == [[0.0, 29.0], [0.5, 25.0], [1.0, 18.0]]
