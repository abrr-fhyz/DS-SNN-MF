"""End-to-end smoke tests on a synthetic OASIS-3-style dataset with tiny volumes."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import ExperimentModule as exp
from config import cfg, parse_ablation
from MODULE.DataModule import (SubjectDataset, load_dataset, longitudinal_collate_fn, make_stratified_folds, set_seed,
                               split_sequences)
from MODULE.FusionModule import DSSNMMF
from MODULE.LongitudinalModule import forward_sequence
from OtherModules import tune_clinical
from OtherModules.baselines import _matrix, run_baselines

SHAPE = (16, 16, 16)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """24 subjects (8 per class) × 2 visits with informative clinical features and random MRI."""
    rng = np.random.default_rng(0)
    cdr_rows, demo_rows, fs_rows = [], [], []
    for i in range(24):
        label = i % 3
        subject = f"OAS3{i:04d}"
        demo_rows.append({'OASISID': subject, 'GENDER': 1 + i % 2, 'EDUC': 12 + i % 5,
                          'AgeatEntry': 70 + 3 * label + rng.normal()})
        pet_id, ct_id = f"{subject}_AV45_d0300", f"{subject}_CT_d0300"
        pet_raw = tmp_path / pet_id / 'pet1' / f"sub-{subject}_ses-d0300_acq-AV45_pet.nii.gz"
        ct_raw = tmp_path / ct_id / 'CT1' / f"sub-{subject}_sess-d0300_CT.nii.gz"
        pet_raw.parent.mkdir(parents=True)
        ct_raw.parent.mkdir(parents=True)
        pet_raw.write_bytes(b'')
        ct_raw.write_bytes(b'')
        for sid in (pet_id, ct_id):
            tensor = tmp_path / cfg.PROCESSED_SUBDIR / sid / f"tensor_{SHAPE[0]}x{SHAPE[1]}x{SHAPE[2]}.pt"
            tensor.parent.mkdir(parents=True)
            torch.save(torch.rand(1, *SHAPE), tensor)
        for day in (100, 500):
            mri_id = f"{subject}_MR_d{day:04d}"
            raw = tmp_path / mri_id / 'anat1' / f"sub-{subject}_ses-d{day:04d}_T1w.nii.gz"
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b'')
            tensor = tmp_path / cfg.PROCESSED_SUBDIR / mri_id / f"tensor_{SHAPE[0]}x{SHAPE[1]}x{SHAPE[2]}.pt"
            tensor.parent.mkdir(parents=True)
            torch.save(torch.rand(1, *SHAPE), tensor)
            cdr_rows.append({'OASISID': subject, 'days_to_visit': day, 'CDRTOT': [0, 0.5, 1][label]})
            icv = 1.5e6 + rng.normal() * 5e4
            fs_rows.append({'MR_session': mri_id, 'IntraCranialVol': icv,
                            'TotalGrayVol': icv * (0.40 - 0.02 * label), 'CorticalWhiteMatterVol': icv * 0.30})
    pd.DataFrame(cdr_rows).to_csv(tmp_path / cfg.OASIS3_CDR_FILE, index=False)
    pd.DataFrame(demo_rows).to_csv(tmp_path / cfg.OASIS3_DEMOGRAPHICS_FILE, index=False)
    pd.DataFrame(fs_rows).to_csv(tmp_path / cfg.OASIS3_FREESURFER_FILE, index=False)

    monkeypatch.setitem(cfg.DATASETS['oasis3'], 'root', tmp_path)
    monkeypatch.setitem(cfg.DATASETS['oasis3'], 'clinical_cols', ('Age', 'EDUC', 'MF'))
    monkeypatch.setitem(cfg.DATASETS['oasis3'], 'mri_roi_cols', ('eTIV', 'nWBV'))
    for key, value in dict(DATASET='oasis3', MRI_SHAPE=SHAPE, VIEW_SHAPE=SHAPE, NUM_EPOCHS=2, MIN_EPOCHS=1,
                           CHECKPOINT_WARMUP=1, PATIENCE=1, N_FOLDS=2, REPEATS=1, USE_CV=True, BATCH_SIZE=4,
                           GRAD_ACCUM_STEPS=1, NUM_WORKERS=0, BOOTSTRAP_ROUNDS=20, CKPT_MAX_OVERFIT_GAP=1.0,
                           FREEZE_ENCODER_EPOCHS=0, MRI_ENCODER='snn',
                           OUT_DIR=tmp_path / 'runs', ABLATION='full',
                           CLINICAL_ENSEMBLE_MEMBERS=('rf', 'extratrees', 'svm')).items():
        monkeypatch.setattr(cfg, key, value)
    return tmp_path


def test_oasis3_loader_on_synthetic_tree(synthetic):
    sequences = load_dataset()
    assert len(sequences) == 24 and all(len(s) == 2 for s in sequences)
    assert sequences[0][0]['clinical_raw'].shape == (3,)
    assert sequences[0][0]['mri_roi_raw'].shape == (2,)
    assert [s[-1]['label'] for s in sequences[:3]] == [0, 1, 2]
    assert sequences[0][0]['pet_id'] == f"{sequences[0][0]['subject_id']}_AV45_d0300"
    assert sequences[0][0]['ct_id'] == f"{sequences[0][0]['subject_id']}_CT_d0300"


def test_pet_only_drops_visits_without_a_scan(synthetic, monkeypatch):
    sequences = load_dataset()
    sequences[0] = [{**v, 'pet_id': None} for v in sequences[0]]
    sequences[1][0]['pet_id'] = None
    monkeypatch.setattr(cfg, 'ABLATION', 'pet')
    kept = exp._drop_unscanned(sequences)
    assert len(kept) == 23 and len(kept[0]) == 1
    monkeypatch.setattr(cfg, 'ABLATION', 'full')
    assert exp._drop_unscanned(sequences) is sequences


def test_a_source_inside_fusion_is_the_same_model_as_its_own_run(synthetic, monkeypatch):
    """MRI once scored far worse inside fusion than alone, and only the fused score was reported."""
    sequences = load_dataset()
    data = split_sequences(sequences, make_stratified_folds(sequences, 2, 0, 0.2)[0])
    runs = {}
    for ablation in ('mri', 'full'):
        monkeypatch.setattr(cfg, 'ABLATION', ablation)
        set_seed(7)
        runs[ablation], _ = exp.run_split(data, torch.device('cpu'), str(synthetic / f'{ablation}.pt'))
    assert set(runs['full']['sources_alone']) == {'mri', 'pet', 'ct', 'clinical'}
    assert runs['full']['sources_alone']['mri']['auroc'] == pytest.approx(runs['mri']['test_auroc'], abs=1e-6)
    alone, fused = torch.load(synthetic / 'mri.pt'), torch.load(synthetic / 'full.pt')
    assert all(torch.allclose(fused[k], v, atol=1e-5) for k, v in alone.items())
    assert cfg.ABLATION == 'full' and cfg.NUM_EPOCHS == 2          # settings are restored


def test_equal_sources_carry_equal_evidence(synthetic, monkeypatch):
    """MRI and clinical give the same total evidence; PET and CT less; a missing scan gives none."""
    monkeypatch.setattr(cfg, 'BRANCH_RELIABILITY', dict(mri=0.7, pet=0.5, ct=0.3, clinical=0.7))
    model, seen = DSSNMMF().eval(), {}
    model.clinical_encoder.fit(np.random.default_rng(0).normal(size=(24, 3)), np.arange(24) % 3)
    discount = model._discount
    model._discount = lambda named, n: [seen.__setitem__(k, b[:, 7]) or (k, b) for k, b in discount(named, n)]
    model(mri=torch.rand(2, 1, *SHAPE), pet=torch.rand(2, 1, *SHAPE), ct=torch.rand(2, 1, *SHAPE),
          clinical=torch.randn(2, 3), mri_roi=torch.randn(2, 2), has_pet=torch.tensor([True, False]))
    assert torch.allclose(seen['mri'], seen['clinical'])
    assert seen['mri'][0] < seen['pet'][0] < seen['ct'][0] < 1 and seen['pet'][1] == 1


@pytest.mark.parametrize('source', ['mri', 'pet', 'ct'])
def test_encoder_learns_the_regional_measurements(synthetic, monkeypatch, source):
    """The regional loss reaches the encoder, and imputed values are not used as targets."""
    monkeypatch.setattr(cfg, 'ABLATION', source)
    model = DSSNMMF()
    cols = {s: len(cfg.roi_cols(s)) for s in ('mri', 'pet', 'ct')}
    x = {**{s: torch.rand(3, 1, *SHAPE) for s in cols}, **{f'{s}_roi': torch.randn(3, n) for s, n in cols.items()}}
    seen = torch.tensor([[True] * 3, [True] * 3, [False] * 3])
    out = model(**x, roi_seen=seen)
    out['region_loss'].backward()
    encoder = model.shared_encoder if source == 'mri' else getattr(model, f'{source}_encoder')
    assert encoder.stem.conv.weight.grad.abs().sum() > 0
    assert 'region_loss' not in model(**x, roi_seen=torch.zeros_like(seen))


def test_pet_and_ct_regions_measure_uptake_and_fluid():
    from MODULE import RegionModule as reg
    shape = (96, 96, 96)
    brain, pet, ct = np.ones(shape, bool), np.full(shape, 0.4, np.float32), np.full(shape, 0.45, np.float32)
    for box in reg.CORTEX:
        pet[reg._box(shape, box)] = 0.8
    ct[reg._box(shape, reg.VENTRICLES)] = 0.1
    assert reg.pet_regions(pet, brain, 'PIB') == pytest.approx([2.0, 1.0], abs=1e-4)
    assert np.isnan(reg.pet_regions(pet, brain, 'FDG')).all()
    fluid, ventricle = reg.ct_regions(ct, brain)
    assert 0 < fluid < 0.1 and ventricle == pytest.approx(0.1, abs=1e-4)


@pytest.mark.parametrize('norm, kind', [('gn', torch.nn.GroupNorm), ('bn', torch.nn.BatchNorm3d)])
def test_pet_ct_norm_leaves_mri_alone_and_handles_one_scan(synthetic, monkeypatch, norm, kind):
    monkeypatch.setattr(cfg, 'ABLATION', 'mri+pet')
    monkeypatch.setattr(cfg, 'PET_CT_NORM', norm)
    model = DSSNMMF()
    assert isinstance(model.pet_encoder.stem.norm, kind) and isinstance(model.shared_encoder.stem.norm, torch.nn.BatchNorm3d)
    out = model(mri=torch.rand(2, 1, *SHAPE), pet=torch.rand(2, 1, *SHAPE), mri_roi=torch.randn(2, 2),
                has_pet=torch.tensor([True, False]))
    assert torch.isfinite(out['decision']).all()


def test_firing_rates_cover_only_encoders_that_ran(synthetic, monkeypatch):
    monkeypatch.setattr(cfg, 'CLINICAL_MODEL', 'mlp')
    model = DSSNMMF()
    model(mri=torch.rand(2, 1, *SHAPE), pet=torch.rand(2, 1, *SHAPE), ct=torch.rand(2, 1, *SHAPE),
          clinical=torch.randn(2, 3), mri_roi=torch.randn(2, 2),
          has_pet=torch.tensor([True, False]), has_ct=torch.tensor([False, False]))
    rates = model.firing_rates()
    assert set(rates) == {'mri', 'pet'}
    rates['mri'].backward()                    # the penalty reaches the encoder weights
    assert model.shared_encoder.stem.conv.weight.grad.abs().sum() > 0


def test_parse_ablation_full_and_subsets():
    assert parse_ablation('full') == frozenset({'mri', 'pet', 'ct', 'clinical'})
    assert parse_ablation('mri+pet') == frozenset({'mri', 'pet'})
    assert parse_ablation('clinical') == frozenset({'clinical'})
    with pytest.raises(ValueError, match='Unknown'):
        parse_ablation('eeg')


def test_missing_pet_ct_use_vacuous_mass(synthetic, monkeypatch):
    monkeypatch.setattr(cfg, 'ABLATION', 'full')
    monkeypatch.setattr(cfg, 'CLINICAL_MODEL', 'mlp')
    model = DSSNMMF()
    model.eval()
    B = 2
    mri = torch.rand(B, 1, *SHAPE)
    pet = torch.rand(B, 1, *SHAPE)
    ct = torch.rand(B, 1, *SHAPE)
    clinical = torch.randn(B, 3)
    has_pet = torch.tensor([True, False])
    has_ct = torch.tensor([False, True])
    out = model(mri=mri, pet=pet, ct=ct, clinical=clinical, has_pet=has_pet, has_ct=has_ct,
                mri_roi=torch.randn(B, 2))
    assert out['decision'].shape == (B, 3) and out['m_fused'].shape == (B, 8)


@pytest.mark.parametrize('ablation', ['full', 'clinical', 'mri', 'pet', 'ct'])
def test_cv_run_writes_report(synthetic, monkeypatch, ablation):
    monkeypatch.setattr(cfg, 'ABLATION', ablation)
    run_dir = synthetic / 'run'
    summary = exp.run_experiment(torch.device('cpu'), run_dir=run_dir)

    for name in ('config.json', 'summary.json', 'oof_predictions.csv', 'run.log', 'fold_r1f1_best.pt'):
        assert (run_dir / name).exists(), name
    assert json.loads((run_dir / 'config.json').read_text())['ABLATION'] == ablation
    oof = pd.read_csv(run_dir / 'oof_predictions.csv')
    assert len(oof) == 24 and oof['subject_idx'].nunique() == 24
    assert {'pred', 'pred_rf', 'pred_logreg', 'p_CN', 'uncertainty'} <= set(oof.columns)
    assert 0.0 <= summary['test_acc']['mean'] <= 1.0 and len(summary['test_acc']['values']) == 2
    pooled = json.loads((run_dir / 'summary.json').read_text())['pooled_oof']
    assert set(pooled) == {'model', 'logreg', 'rf'} and 'ci95' in pooled['model']


def test_repeats_and_single_split(synthetic, monkeypatch):
    monkeypatch.setattr(cfg, 'ABLATION', 'clinical')
    monkeypatch.setattr(cfg, 'REPEATS', 2)
    summary = exp.run_experiment(torch.device('cpu'), run_dir=synthetic / 'rep')
    assert len(summary['test_acc']['values']) == 4

    monkeypatch.setattr(cfg, 'USE_CV', False)
    summary = exp.run_experiment(torch.device('cpu'), run_dir=synthetic / 'single')
    assert len(summary['test_acc']['values']) == 1


def test_split_run_is_deterministic(synthetic):
    sequences = load_dataset()
    indices = make_stratified_folds(sequences, 2, 0, 0.2)[0]
    runs = []
    for k in range(2):
        set_seed(7)
        _, preds = exp.run_split(split_sequences(sequences, indices), torch.device('cpu'),
                                 str(synthetic / f'ckpt{k}.pt'))
        runs.append(preds.probs)
    assert np.allclose(runs[0], runs[1], atol=1e-5)


def test_baselines_share_folds_and_cover_all_subjects(synthetic):
    sequences = load_dataset()
    folds = make_stratified_folds(sequences, 2, 0, 0.2)
    res = run_baselines(sequences, folds)
    assert set(res) == {'logreg', 'rf'} and all((r['oof'] >= 0).all() for r in res.values())
    assert all(len(r['folds']) == 2 for r in res.values())


def test_baselines_see_the_same_inputs_as_a_clinical_only_run(synthetic, monkeypatch):
    sequences = load_dataset()
    assert _matrix(sequences, np.arange(4), True)[0].shape == (4, 5)
    monkeypatch.setattr(cfg, 'ABLATION', 'clinical')
    assert _matrix(sequences, np.arange(4), True)[0].shape == (4, 3)


def test_clinical_tuning_matches_the_pipeline(synthetic, monkeypatch):
    """The tuning table covers every setting, and its visit combination equals a clinical-only run's."""
    sequences = load_dataset()
    folds = make_stratified_folds(sequences, 2, 0, 0.2)
    scores = tune_clinical.evaluate(sequences, folds, inner=2)
    assert len(scores) == 25 and all(len(rows) == 4 for rows in scores.values())
    assert 'current settings' in tune_clinical.report(scores)

    monkeypatch.setattr(cfg, 'ABLATION', 'clinical')
    data = split_sequences(sequences, folds[0])
    model = DSSNMMF().eval()
    model.clinical_encoder.fit(*exp._clinical_xy(data['train'], 'all'))
    batch = longitudinal_collate_fn([SubjectDataset(data['test'])[i] for i in range(len(data['test']))])
    X = np.stack([v['clinical'] for s in data['test'] for v in s]).astype(np.float64)
    p, lengths = model.clinical_encoder.predict_proba(X), [len(s) for s in data['test']]
    for score_on, expected in (('all', tune_clinical._combine_visits(p, lengths)), ('last', p[np.cumsum(lengths) - 1])):
        monkeypatch.setattr(cfg, 'SCORE_VISITS', score_on)
        got = forward_sequence(model, batch['visits'], torch.device('cpu'))['decision'].numpy()
        assert (got.argmax(1) == expected.argmax(1)).all()
        if score_on == 'all':
            assert np.allclose(got, expected, atol=1e-4)


def test_bootstrap_ci_orders_and_pairs():
    labels = np.tile([0, 1, 2], 20)
    good = np.where(np.arange(60) % 10 == 0, (labels + 1) % 3, labels)[None]
    bad = np.where(np.arange(60) % 2 == 0, (labels + 1) % 3, labels)[None]
    out = exp.bootstrap_comparison(labels, {'model': good, 'base': bad}, 'model', rounds=200, seed=0)
    assert out['model']['macro_f1'] > out['base']['macro_f1']
    lo, hi = out['model']['ci95']
    assert lo <= out['model']['macro_f1'] <= hi
    assert out['base']['delta_vs_reference'] > 0 and out['base']['frac_delta_le_zero'] < 0.05


def test_freesurfer_volumes_feed_the_mri_source_only(synthetic, monkeypatch):
    """Changing the volumes must move the MRI evidence, reach no other source, and carry gradient."""
    monkeypatch.setattr(cfg, 'CLINICAL_MODEL', 'mlp')
    x = dict(mri=torch.rand(2, 1, *SHAPE), pet=torch.rand(2, 1, *SHAPE), ct=torch.rand(2, 1, *SHAPE),
             clinical=torch.randn(2, 3))
    for ablation, uses_volumes in (('mri', True), ('clinical', False), ('pet', False), ('pet+ct+clinical', False)):
        monkeypatch.setattr(cfg, 'ABLATION', ablation)
        model = DSSNMMF().eval()
        a, b = (model(**x, mri_roi=torch.full((2, 2), v))['decision'] for v in (-2.0, 2.0))
        assert torch.equal(a, b) != uses_volumes, ablation
    monkeypatch.setattr(cfg, 'ABLATION', 'mri')
    roi = torch.randn(2, 2, requires_grad=True)
    DSSNMMF()(**x, mri_roi=roi)['decision'][:, 0].sum().backward()
    assert roi.grad.abs().sum() > 0
    with pytest.raises(AssertionError, match='FreeSurfer'):
        DSSNMMF()(**x)


def test_freesurfer_volumes_are_scaled_on_train_subjects_only(synthetic):
    sequences = load_dataset()
    fold = exp.make_stratified_folds(sequences, 2)[0]
    for i in fold['test']:
        for v in sequences[i]:
            v['mri_roi_raw'] = v['mri_roi_raw'] * 100
    train = np.stack([v['mri_roi'] for s in exp.split_sequences(sequences, fold)['train'] for v in s])
    assert np.allclose(train.mean(0), 0, atol=1e-4) and np.allclose(train.std(0), 1, atol=1e-3)


def test_forest_tuning_reports_a_verdict_and_restores_config(synthetic):
    sequences, before = load_dataset(), dict(cfg.CLINICAL_FOREST)
    grid = [dict(max_depth=2, min_samples_leaf=5, max_features=None), dict(max_depth=6, min_samples_leaf=2, max_features='sqrt')]
    text = tune_clinical.tune_forest(sequences, make_stratified_folds(sequences, 2, 0, 0.2), inner=2, grid=grid, jobs=1)
    assert text.count('current settings') == 2 and 'Suggested:' in text
    assert cfg.CLINICAL_FOREST == before


def test_source_settings_apply_only_while_that_source_trains(synthetic, monkeypatch):
    seen = {}
    monkeypatch.setattr(cfg, 'SOURCE_SETTINGS', {'pet': {'ENCODER_DROPOUT': 0.11, 'IMAGING_STEPS': 7}})
    monkeypatch.setattr(exp, '_fit_and_test', lambda *a: seen.update({cfg.ABLATION: (cfg.ENCODER_DROPOUT, cfg.IMAGING_STEPS)}))
    before = cfg.ENCODER_DROPOUT, cfg.IMAGING_STEPS
    for source in ('pet', 'ct', 'mri+pet'):
        monkeypatch.setattr(cfg, 'ABLATION', source)
        exp._run_split({}, None, '')
    assert seen == {'pet': (0.11, 7), 'ct': before, 'mri+pet': before}
    assert (cfg.ENCODER_DROPOUT, cfg.IMAGING_STEPS) == before


def test_pet_ct_tuning_suggests_only_clear_gains():
    from EncoderBenchmarks import run_tune_pet_ct as tune
    now = [[.70, .5, .3], [.60, .4, .3], [.65, .4, .3]]
    clear = [[a + g, f, .1] for (a, f, _), g in zip(now, (.05, .06, .05))]
    noisy = [[a + g, f, .3] for (a, f, _), g in zip(now, (.20, -.15, .01))]
    assert 'IMAGING_STEPS' in tune.report('pet', {'now': now, 'steps 300': clear})
    assert 'keep them' in tune.report('pet', {'now': now, 'steps 300': noisy, 'values only': clear})
    assert tune.settings_for('ct', 'penalty 4')['SPIKE_PENALTY'] == {**cfg.SPIKE_PENALTY, 'ct': 4.0}


def test_forest_settings_reach_the_trees():
    """Tuning once compared 32 identical forests because the settings never arrived."""
    from MODULE.ClinicalEnsemble import _estimators
    for _, est in _estimators(0, ('rf', 'extratrees'), dict(max_depth=2, min_samples_leaf=20, max_features=None)):
        assert (est.max_depth, est.min_samples_leaf, est.max_features) == (2, 20, None)
    for _, est in _estimators(0, ('rf', 'extratrees')):
        assert est.max_depth == cfg.CLINICAL_FOREST['max_depth']
