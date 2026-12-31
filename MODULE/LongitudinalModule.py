"""Sequence-level forward for longitudinal training.

When ``train_visits='all'``, each subject is a time-ordered visit list. This module runs the
``DSSNMMF`` forward on all real visits at once, Dempster-accumulates fused BBAs without detaching, and
returns an output dict shaped for ``DSSNNLoss`` against the final-visit label.
"""
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from config import cfg
from MODULE.DataModule import MODEL_KEYS, Sequences
from MODULE.DSModule import TemporalAccumulator, compute_belief_plausibility, pignistic_probability, vacuous_bba


def subject_final_labels(sequences: Sequences) -> List[int]:
    """One label per subject: the final visit's class (sampler / class-weight target)."""
    return [int(seq[-1]['label']) for seq in sequences]


def forward_sequence(model: torch.nn.Module, visit_steps: Sequence[dict],
                     device: torch.device) -> Dict[str, Tensor]:
    """Run ``model`` on every real visit and accumulate each subject's fused BBAs in time order.

    Returns a dict compatible with ``DSSNNLoss``:
    - ``m_fused`` / ``betp`` / ``decision`` / ``pred`` from the accumulated BBA
    - ``aux_logits``, ``K``, conflict / blend / ``train_mask`` from the last real visit
    """
    if not visit_steps:
        raise ValueError("forward_sequence requires at least one visit step")

    # (steps, batch): which visits are real. All of them go through the model in one pass, so padding
    # never reaches an encoder and BatchNorm sees every scan of the batch.
    real = torch.stack([torch.as_tensor(v['has_visit'], dtype=torch.bool).reshape(-1) for v in visit_steps])
    if not bool(real.any(dim=0).all()):
        raise RuntimeError("forward_sequence: a subject has no real visits")
    if cfg.SCORE_VISITS == 'last' and not model.training:
        real = real & (real.flip(0).cumsum(0).flip(0) == 1)      # keep each subject's final visit only
    batch, flat = real.shape[1], real.reshape(-1)
    out = model(**{k: torch.cat([v[k] for v in visit_steps])[flat].to(device) for k in MODEL_KEYS if k in visit_steps[0]})

    step, subject = real.nonzero(as_tuple=True)          # one entry per model row, in time order
    acc = TemporalAccumulator(batch_size=batch, device=device)
    for t in range(len(visit_steps)):
        rows = (step == t).nonzero().view(-1).to(device)
        if len(rows):
            m_t = vacuous_bba(batch, device).index_copy(0, subject[step == t].to(device), out['m_fused'][rows])
            acc.accumulate(m_t, mask=real[t].to(device), detach=False)

    # Each subject's last real visit supplies aux / conflict / blend / train_mask.
    last = torch.tensor([int((subject == b).nonzero().max()) for b in range(batch)], device=device)
    last_out: Dict[str, Tensor] = {k: v[last] for k, v in out.items() if torch.is_tensor(v) and v.ndim}

    m = acc.m_acc
    bel, pl = compute_belief_plausibility(m)
    betp = pignistic_probability(m)

    aux_logits = last_out['aux_logits']
    kmax = last_out['K']
    blend = last_out['decision_blend']
    if blend.ndim == 1:
        blend_b = blend.unsqueeze(1)
    else:
        blend_b = blend

    # Mirror FusionModule decision: clinical blend vs imaging-only softmax already in last visit.
    uses_clinical = bool(getattr(model, 'use_clinical', False))
    pure = bool(getattr(model, 'pure_decision', False)) and not uses_clinical
    if pure or not uses_clinical:
        # Imaging-only: decision is the accumulated BetP of the rebuilt BBAs (or last softmax BBA).
        decision = betp
    else:
        decision = (1.0 - blend_b) * betp + blend_b * F.softmax(aux_logits, dim=1)

    return {
        **{k: out[k] for k in ('region_loss',) if k in out},      # already averaged over every visit
        'm_fused': m,
        'bel': bel,
        'pl': pl,
        'betp': betp,
        'decision': decision,
        'pred': decision.argmax(dim=1),
        'uncertainty': (pl - bel).mean(dim=1),
        'K': kmax,
        'K_sum': last_out.get('K_sum', kmax),
        'K_breakdown': last_out.get('K_breakdown', kmax),
        'conflict_flag': last_out['conflict_flag'],
        'conflict_gate': last_out['conflict_gate'],
        'decision_blend': blend.squeeze(1) if blend.ndim > 1 else blend,
        'aux_logits': aux_logits,
        'train_mask': last_out.get('train_mask', torch.ones(batch, dtype=torch.bool, device=device)),
    }
