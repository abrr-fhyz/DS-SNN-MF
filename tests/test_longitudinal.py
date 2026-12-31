"""Sequence training helpers: forward_sequence gradients and build_loaders modes."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from config import cfg
from ExperimentModule import build_loaders
from MODULE.DataModule import ClinicalScaler, CrossSectionalWrapper, SubjectDataset, longitudinal_collate_fn, make_visit
from MODULE.DSModule import TemporalAccumulator, vacuous_bba
from MODULE.LongitudinalModule import forward_sequence, subject_final_labels
from MODULE.LossModule import DSSNNLoss
from MODULE.TrainerModule import Trainer


def make_sequences(n_per_class=10, n_visits=2, n_features=3, seed=0):
    rng = np.random.default_rng(seed)
    sequences = []
    for label in range(3):
        for k in range(n_per_class):
            visits = [make_visit(f"S{label}_{k}", f"S{label}_{k}_v{v}", v + 1, "x",
                                 rng.normal(label * 2.0, 1.0, n_features),
                                 label if v == n_visits - 1 else 0)
                      for v in range(n_visits)]
            sequences.append(visits)
    return sequences


class _ToyFusion(nn.Module):
    """Minimal stand-in for DSSNMMF: maps clinical → BBA + aux logits."""

    def __init__(self, n_features=3, n_classes=3):
        super().__init__()
        self.use_clinical = True
        self.use_mri = self.use_pet = self.use_ct = False
        self.pure_decision = False
        self.lin = nn.Linear(n_features, n_classes)

    def forward(self, mri=None, clinical=None, pet=None, ct=None, has_pet=None, has_ct=None, mri_roi=None, **_):
        logits = self.lin(clinical)
        evidence = torch.nn.functional.softplus(logits) + 0.1
        s = evidence.sum(dim=1, keepdim=True) + n_classes_theta
        m = vacuous_bba(clinical.shape[0], clinical.device)
        m[:, 1:4] = evidence / s
        m[:, 7] = n_classes_theta / s.squeeze(1)
        betp = m[:, 1:4] / m[:, 1:4].sum(dim=1, keepdim=True).clamp(min=1e-8)
        blend = torch.zeros(clinical.shape[0], device=clinical.device)
        return {
            'm_fused': m, 'bel': m[:, 1:4], 'pl': m[:, 1:4] + m[:, 7:8],
            'betp': betp, 'decision': betp, 'pred': betp.argmax(dim=1),
            'uncertainty': m[:, 7], 'K': torch.zeros(clinical.shape[0], device=clinical.device),
            'K_sum': torch.zeros(clinical.shape[0], device=clinical.device),
            'K_breakdown': torch.zeros(clinical.shape[0], device=clinical.device),
            'conflict_flag': torch.zeros(clinical.shape[0], dtype=torch.bool, device=clinical.device),
            'conflict_gate': torch.zeros(clinical.shape[0], device=clinical.device),
            'decision_blend': blend, 'aux_logits': logits,
            'train_mask': torch.ones(clinical.shape[0], dtype=torch.bool, device=clinical.device),
        }


n_classes_theta = 3.0


def _visit_batch(clinical: torch.Tensor, has_visit=True):
    b = clinical.shape[0]
    shape = (1, 4, 4, 4)
    return {
        'mri': torch.zeros(b, *shape),
        'pet': torch.zeros(b, *shape),
        'ct': torch.zeros(b, *shape),
        'clinical': clinical,
        'has_pet': torch.zeros(b, dtype=torch.bool),
        'has_ct': torch.zeros(b, dtype=torch.bool),
        'has_visit': [has_visit] * b if b > 1 else [has_visit],
    }


def test_subject_final_labels():
    seqs = make_sequences(n_per_class=2, n_visits=3)
    assert subject_final_labels(seqs) == [0, 0, 1, 1, 2, 2]


def test_accumulator_detach_flag_allows_grad():
    device = torch.device('cpu')
    m0 = vacuous_bba(1, device)
    m1 = vacuous_bba(1, device)
    m1 = m1.clone()
    m1[:, 1] = 0.6
    m1[:, 7] = 0.4
    m1 = m1.detach().requires_grad_(True)
    acc = TemporalAccumulator(1, device)
    acc.accumulate(m1, detach=False)
    acc.m_acc[:, 1].sum().backward()
    assert m1.grad is not None and float(m1.grad.abs().sum()) > 0


def test_forward_sequence_differs_from_last_and_backprops(monkeypatch):
    monkeypatch.setattr(cfg, 'ABLATION', 'clinical')
    model = _ToyFusion()
    device = torch.device('cpu')
    v0 = _visit_batch(torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32))
    v1 = _visit_batch(torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32))
    out_seq = forward_sequence(model, [v0, v1], device)
    out_last = model(**{k: v1[k] for k in ('mri', 'pet', 'ct', 'clinical', 'has_pet', 'has_ct')})
    assert out_seq['m_fused'].shape == (1, 8)
    assert not torch.allclose(out_seq['m_fused'], out_last['m_fused'], atol=1e-5)

    loss_fn = DSSNNLoss()
    labels = torch.tensor([2], dtype=torch.long)
    losses = loss_fn(out_seq, labels)
    losses['total'].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(float(g.abs().sum()) > 0 for g in grads)


def test_build_loaders_sequence_vs_last(monkeypatch):
    monkeypatch.setattr(cfg, 'ABLATION', 'clinical')
    monkeypatch.setattr(cfg, 'BATCH_SIZE', 2)
    monkeypatch.setattr(cfg, 'NUM_WORKERS', 0)
    seqs = make_sequences(n_per_class=3, n_visits=2)
    # Scale so clinical keys exist.
    data = {
        'train': ClinicalScaler().fit(seqs[:6]).transform(seqs[:6]),
        'val': ClinicalScaler().fit(seqs[:6]).transform(seqs[6:7]),
        'test': ClinicalScaler().fit(seqs[:6]).transform(seqs[7:9]),
    }

    monkeypatch.setattr(cfg, 'TRAIN_VISITS', 'all')
    train_all, val_all, test_all, long_all, *_ = build_loaders(data)
    batch_all = next(iter(train_all))
    assert 'visits' in batch_all
    assert batch_all['label'].ndim == 1
    # Sequence mode: val/test are also full-sequence, and the separate long_loader is dropped
    # (test_loader already is the sequence-based longitudinal loader).
    assert 'visits' in next(iter(val_all))
    assert 'visits' in next(iter(test_all))
    assert long_all is None

    monkeypatch.setattr(cfg, 'TRAIN_VISITS', 'last')
    train_last, val_last, test_last, long_last, *_ = build_loaders(data)
    batch_last = next(iter(train_last))
    assert 'visits' not in batch_last
    assert 'clinical' in batch_last and 'label' in batch_last
    # Cross-sectional mode: val/test stay last-visit, and the separate full-sequence long_loader
    # is still built for the evaluate_longitudinal diagnostic.
    assert 'visits' not in next(iter(val_last))
    assert 'visits' not in next(iter(test_last))
    assert long_last is not None
    assert 'visits' in next(iter(long_last))


def test_predict_dispatches_sequence_batches(monkeypatch):
    """Trainer.predict should run forward_sequence on sequence batches and the plain forward
    on cross-sectional batches, producing different (non-degenerate) per-subject predictions."""
    monkeypatch.setattr(cfg, 'ABLATION', 'clinical')
    seqs = make_sequences(n_per_class=2, n_visits=2, n_features=3)
    scaled = ClinicalScaler().fit(seqs).transform(seqs)
    model = _ToyFusion()
    trainer = Trainer(model, device=torch.device('cpu'))

    seq_loader = DataLoader(SubjectDataset(scaled), batch_size=2, shuffle=False,
                            collate_fn=longitudinal_collate_fn)
    preds_seq = trainer.predict(seq_loader)
    assert preds_seq.labels.shape[0] == len(scaled)
    assert preds_seq.probs.shape == (len(scaled), 3)

    last_loader = DataLoader(CrossSectionalWrapper(scaled, visits='last'), batch_size=2, shuffle=False)
    preds_last = trainer.predict(last_loader)
    assert preds_last.probs.shape == preds_seq.probs.shape
    assert not np.allclose(preds_seq.probs, preds_last.probs)


def test_forward_sequence_matches_visit_by_visit():
    """Subjects with 1, 3 and 2 visits: one batched pass equals stepping through each subject alone,
    and padding never reaches the model."""
    model, device, rows_seen = _ToyFusion(), torch.device('cpu'), []
    model.register_forward_pre_hook(lambda m, a, kw: rows_seen.append(len(kw['clinical'])), with_kwargs=True)
    counts, x = [1, 3, 2], torch.randn(3, 3, 3)          # step, subject, feature
    steps = []
    for t in range(3):
        step = _visit_batch(x[t])
        step['has_visit'] = [t < n for n in counts]
        steps.append(step)
    out = forward_sequence(model, steps, device)
    assert rows_seen == [6]
    for b, n in enumerate(counts):
        acc = TemporalAccumulator(1, device)
        for t in range(n):
            single = model(clinical=x[t, b:b + 1])
            acc.accumulate(single['m_fused'])
        assert torch.allclose(out['m_fused'][b:b + 1], acc.m_acc, atol=1e-6)
        assert torch.allclose(out['aux_logits'][b:b + 1], single['aux_logits'], atol=1e-6)


def test_score_visits_last_uses_the_final_visit_in_evaluation_only(monkeypatch):
    monkeypatch.setattr(cfg, 'SCORE_VISITS', 'last')
    model, device, counts, x = _ToyFusion(), torch.device('cpu'), [1, 3, 2], torch.randn(3, 3, 3)
    steps = [{**_visit_batch(x[t]), 'has_visit': [t < n for n in counts]} for t in range(3)]
    trained = forward_sequence(model.train(), steps, device)['m_fused']
    scored = forward_sequence(model.eval(), steps, device)['m_fused']
    final = model(clinical=torch.stack([x[n - 1, b] for b, n in enumerate(counts)]))['m_fused']
    assert torch.allclose(scored, final, atol=1e-6) and not torch.allclose(trained, final, atol=1e-3)
