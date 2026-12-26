"""Sequence-level forward for longitudinal training.

When ``train_visits='all'``, each subject is a time-ordered visit list. This module runs the
existing per-visit ``DSSNMMF`` forward, Dempster-accumulates fused BBAs without detaching, and
returns an output dict shaped for ``DSSNNLoss`` against the final-visit label.
"""
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from MODULE.DataModule import Sequences
from MODULE.DSModule import TemporalAccumulator, compute_belief_plausibility, pignistic_probability


def subject_final_labels(sequences: Sequences) -> List[int]:
    """One label per subject: the final visit's class (sampler / class-weight target)."""
    return [int(seq[-1]['label']) for seq in sequences]


def _model_kwargs(visit: dict, device: torch.device) -> dict:
    keys = ('mri', 'pet', 'ct', 'clinical', 'has_pet', 'has_ct')
    return {k: visit[k].to(device) for k in keys if k in visit}


def forward_sequence(model: torch.nn.Module, visit_steps: Sequence[dict],
                     device: torch.device) -> Dict[str, Tensor]:
    """Run ``model`` on each padded visit step and accumulate fused BBAs.

    Returns a dict compatible with ``DSSNNLoss``:
    - ``m_fused`` / ``betp`` / ``decision`` / ``pred`` from the accumulated BBA
    - ``aux_logits``, ``K``, conflict / blend / ``train_mask`` from the last real visit
    """
    if not visit_steps:
        raise ValueError("forward_sequence requires at least one visit step")

    batch = visit_steps[0]['clinical'].shape[0] if 'clinical' in visit_steps[0] \
        else visit_steps[0]['mri'].shape[0]
    acc = TemporalAccumulator(batch_size=batch, device=device)
    last_out: Dict[str, Tensor] = {}

    for visit in visit_steps:
        real = torch.as_tensor(visit['has_visit'], dtype=torch.bool, device=device)
        if real.ndim == 0:
            real = real.unsqueeze(0)
        if not bool(real.any()):
            continue
        out = model(**_model_kwargs(visit, device))
        acc.accumulate(out['m_fused'], mask=real, detach=False)
        # Chronologically last real visit supplies aux / conflict / blend / train_mask.
        if not last_out:
            last_out = {k: v for k, v in out.items() if torch.is_tensor(v)}
        else:
            for key, value in out.items():
                if not torch.is_tensor(value) or value.shape[0] != batch:
                    continue
                if value.ndim == 1:
                    last_out[key] = torch.where(real, value, last_out[key])
                else:
                    mask = real.view(-1, *([1] * (value.ndim - 1)))
                    last_out[key] = torch.where(mask, value, last_out[key])

    if not last_out:
        raise RuntimeError("forward_sequence: no real visits in the batch")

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
        **{k: last_out[k] for k in ('imaging_betp',) if k in last_out},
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
