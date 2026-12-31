"""DS-SNN-MF: MRI, PET and CT encoders and a clinical source, fused with Dempster-Shafer theory.

    MRI (MTL crop) ─ enc ─ + FreeSurfer volumes ─ class head ─┐
    PET (whole)    ─ SNN ─ + SUVR, tracer ─────── class head ─┤ discount, gated sequential ─ BetP ─ decision
    CT  (whole)    ─ SNN ─ + CSF, ventricles ──── class head ─┤ combination
    clinical       ─ tabular ensemble ────────────────────────┘

Every source has its own class head, is trained on its own (``ExperimentModule``) and then frozen; its
probabilities become a BBA with the same evidence for each source. While training, each encoder also
predicts its regional measurements from the image alone (``region_loss``).
With ``cfg.CLINICAL_MODEL='mlp'`` everything is trained jointly instead: evidential heads, and a clinical
softmax blended into the decision as conflict K rises.

``enc`` is the pretrained 2.5D encoder or the SNN (``cfg.MRI_ENCODER``).
Missing PET/CT skip that encoder and contribute a vacuous BBA (Dempster identity).
``cfg.ABLATION`` is ``full`` or a plus-separated subset of ``mri``, ``pet``, ``ct``, ``clinical``.
``cfg.CLINICAL_MODEL`` is ``mlp`` or ``ensemble``.
"""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from config import cfg
from MODULE.ClinicalEnsemble import ClinicalEnsemble, proba_to_bba
from MODULE.ClinicalMLP import ClinicalMLP
from MODULE.DSModule import (ConflictDetectionModule, DSEvidenceLayer, compute_belief_plausibility,
                      conflict_breakdown, discount_bba, pignistic_probability, vacuous_bba)
from MODULE.Imaging2p5D import Pretrained2p5DEncoder
from MODULE.SNNModule import SNN3DEncoderV2


def extract_view(mri: Tensor, box: Tuple[float, ...], out_shape: Tuple[int, int, int]) -> Tensor:
    """Crop the fractional box (z0, z1, y0, y1, x0, x1) from (B, C, D, H, W) and resize."""
    sizes = mri.shape[2:]
    slices = []
    for axis, size in enumerate(sizes):
        lo, hi = box[2 * axis], box[2 * axis + 1]
        start = int(lo * size)
        slices.append(slice(start, max(int(hi * size), start + 1)))
    crop = mri[:, :, slices[0], slices[1], slices[2]]
    return F.interpolate(crop, size=out_shape, mode='trilinear', align_corners=False)


def _as_mask(flag: Optional[Tensor], batch: int, device: torch.device) -> Tensor:
    if flag is None:
        return torch.ones(batch, dtype=torch.bool, device=device)
    return flag.reshape(-1).to(device=device, dtype=torch.bool)


class DSSNMMF(nn.Module):
    def __init__(self, n_clinical_features: Optional[int] = None, n_classes: int = cfg.NUM_CLASSES):
        super().__init__()
        n_clinical = n_clinical_features or len(cfg.CLINICAL_COLS)
        self.n_roi = len(cfg.MRI_ROI_COLS)
        self.view_names = list(cfg.MRI_VIEWS)
        self.views = dict(cfg.MRI_VIEWS)
        self.out_shape = cfg.VIEW_SHAPE
        self.ablation = cfg.ABLATION
        self.sources = cfg.active_sources()
        self.use_mri = 'mri' in self.sources
        self.use_pet = 'pet' in self.sources
        self.use_ct = 'ct' in self.sources
        self.use_clinical = 'clinical' in self.sources
        self.uses_ensemble = cfg.clinical_is_ensemble()
        self.separate = self.uses_ensemble or not self.use_clinical      # sources trained one by one
        self.aux_clinical_only = cfg.AUX_CLINICAL_ONLY and self.use_clinical
        self.reliability = dict(cfg.BRANCH_RELIABILITY)
        self.ds_clinical = None
        self._rates: Dict[str, List[Tensor]] = {}     # firing rates of the last forward pass, per source

        if self.use_mri:
            self._build_mri_branch(n_classes)
        if self.use_pet:
            self.pet_encoder = SNN3DEncoderV2(in_ch=1, out_dim=cfg.VIEW_FEAT_DIM, dropout=cfg.ENCODER_DROPOUT, norm=cfg.PET_CT_NORM)
        if self.use_ct:
            self.ct_encoder = SNN3DEncoderV2(in_ch=1, out_dim=cfg.VIEW_FEAT_DIM, dropout=cfg.ENCODER_DROPOUT, norm=cfg.PET_CT_NORM)
        if self.use_clinical:
            if self.uses_ensemble:
                self.clinical_encoder = ClinicalEnsemble(n_features=n_clinical, n_classes=n_classes)
            else:
                self.clinical_encoder = ClinicalMLP(n_features=n_clinical)
                cap = cfg.CLINICAL_EVIDENCE_CAP_STANDALONE if self.sources == {'clinical'} else cfg.EVIDENCE_CAP
                self.ds_clinical = DSEvidenceLayer(cfg.CLINICAL_FEAT_DIM, n_classes, evidence_cap=cap)

        imaging = [s for s in ('mri', 'pet', 'ct') if s in self.sources]
        if self.separate:
            width = {s: cfg.VIEW_FEAT_DIM * (len(self.view_names) if s == 'mri' else 1) for s in imaging}
            self.targets = {s: [i for i, c in enumerate(cfg.roi_cols(s)) if c not in cfg.REGION_NO_TARGET] for s in imaging}
            self.feat_norms = nn.ModuleDict({s: nn.LayerNorm(w) for s, w in width.items()})
            self.heads = nn.ModuleDict({s: nn.Sequential(nn.Dropout(0.1), nn.Linear(w + len(cfg.roi_cols(s)), n_classes))
                                        for s, w in width.items()})
            self.region_heads = nn.ModuleDict({s: nn.Linear(w, len(self.targets[s])) for s, w in width.items() if self.targets[s]})
        else:
            if self.use_pet:
                self.ds_pet = self._evidence_layer(cfg.VIEW_FEAT_DIM, n_classes)
            if self.use_ct:
                self.ds_ct = self._evidence_layer(cfg.VIEW_FEAT_DIM, n_classes)
            if self.aux_clinical_only:
                aux_in = cfg.CLINICAL_FEAT_DIM
            else:
                n_img = (len(self.view_names) if self.use_mri else 0) + int(self.use_pet) + int(self.use_ct)
                aux_in = n_img * cfg.VIEW_FEAT_DIM + (self.n_roi if self.use_mri else 0) + (cfg.CLINICAL_FEAT_DIM if self.use_clinical else 0)
            self.aux_head = nn.Sequential(nn.Dropout(cfg.ENCODER_DROPOUT), nn.Linear(aux_in, n_classes))
        self.cdm = ConflictDetectionModule()

        self.pure_decision = self.separate or (self.ablation != 'full' and cfg.ABLATION_PURE_DECISION)
        self.blend_base = min(max(cfg.DECISION_BLEND, 0.0), 1.0)
        self.blend_max = min(max(cfg.DECISION_BLEND_MAX, 0.0), 1.0)

    @staticmethod
    def _evidence_layer(feat_dim: int, n_classes: int) -> DSEvidenceLayer:
        return DSEvidenceLayer(feat_dim, n_classes, evidence_cap=cfg.MRI_EVIDENCE_CAP, evidence_scale=cfg.MRI_EVIDENCE_SCALE)

    def _make_mri_encoder(self, in_ch: int) -> nn.Module:
        """MRI view encoder selected by ``cfg.MRI_ENCODER`` (PET/CT always use ``SNN3DEncoderV2``)."""
        kind = str(getattr(cfg, 'MRI_ENCODER', 'snn') or 'snn').strip().lower()
        if kind == 'pretrained_2p5d':
            return Pretrained2p5DEncoder(in_ch=in_ch, out_dim=cfg.VIEW_FEAT_DIM,
                                         slice_stride=cfg.PRETRAINED_2P5D_SLICE_STRIDE,
                                         unfreeze_last_block=cfg.PRETRAINED_2P5D_UNFREEZE_LAST,
                                         dropout=cfg.ENCODER_DROPOUT)
        if kind == 'snn':
            return SNN3DEncoderV2(in_ch=in_ch, out_dim=cfg.VIEW_FEAT_DIM, dropout=cfg.ENCODER_DROPOUT)
        raise ValueError(f"Unknown MRI_ENCODER {kind!r}; use 'snn' or 'pretrained_2p5d'")

    def _build_mri_branch(self, n_classes: int) -> None:
        in_ch = cfg.mri_in_channels()
        if cfg.SHARE_MRI_ENCODER:
            self.shared_encoder = self._make_mri_encoder(in_ch)
            self.encoders = None
        else:
            self.shared_encoder = None
            self.encoders = nn.ModuleDict({n: self._make_mri_encoder(in_ch) for n in self.view_names})
        if not self.separate:
            self.ds_layers = nn.ModuleDict({
                n: self._evidence_layer(cfg.VIEW_FEAT_DIM + (self.n_roi if i == 0 else 0), n_classes)
                for i, n in enumerate(self.view_names)})   # volumes join the first view only (counted once)

    def _fold(self, bbas: List[Tensor]):
        """Sequentially fuse BBAs. Returns (m, K_max, K_sum, flag, gate_max, breakdown)."""
        m = bbas[0]
        zeros = torch.zeros(m.shape[0], device=m.device)
        K_max, K_sum, gate_max = zeros, zeros, zeros
        flag = torch.zeros(m.shape[0], dtype=torch.bool, device=m.device)
        breakdown = None
        for other in bbas[1:]:
            breakdown = conflict_breakdown(m, other)
            m, K, flag_new, gate = self.cdm(m, other)
            K_sum, K_max = K_sum + K, torch.maximum(K_max, K)
            gate_max, flag = torch.maximum(gate_max, gate), flag | flag_new
        return m, K_max, K_sum, flag, gate_max, breakdown

    def _discount(self, named: List[Tuple[str, Tensor]], n_present: Tensor) -> List[Tuple[str, Tensor]]:
        """Shafer discounting by branch reliability, only on samples with ≥2 present sources."""
        if not self.reliability or not named:
            return named
        should = (n_present >= 2).to(dtype=named[0][1].dtype)
        out = []
        for name, bba in named:
            alpha = self.reliability.get('mri' if name in self.views else name)
            if alpha is None or alpha >= 1.0:
                out.append((name, bba))
                continue
            r = torch.where(should >= 1, torch.full_like(should, float(alpha)), torch.ones_like(should))
            out.append((name, discount_bba(bba, r)))
        return out

    def _blend(self, K_max: Tensor) -> Tensor:
        """Weight of the aux head in the decision, rising with conflict."""
        if self.pure_decision:
            return torch.zeros_like(K_max).unsqueeze(1)
        gate = torch.sigmoid(cfg.DECISION_BLEND_SHARPNESS * (K_max - cfg.DECISION_BLEND_KAPPA))
        return (self.blend_base + (self.blend_max - self.blend_base) * gate).clamp(0.0, 1.0).unsqueeze(1)

    def _train_mask(self, batch: int, device: torch.device,
                    has_pet: Optional[Tensor], has_ct: Optional[Tensor]) -> Tensor:
        """Rows the loss should see. Imaging-only PET/CT skips visits with no scan."""
        if self.use_clinical or self.use_mri:
            return torch.ones(batch, dtype=torch.bool, device=device)
        mask = torch.zeros(batch, dtype=torch.bool, device=device)
        if self.use_pet:
            mask = mask | _as_mask(has_pet, batch, device)
        if self.use_ct:
            mask = mask | _as_mask(has_ct, batch, device)
        return mask

    def _record_rate(self, source: str, encoder: nn.Module) -> None:
        if isinstance(encoder, SNN3DEncoderV2):
            self._rates.setdefault(source, []).append(encoder.firing_rate())

    def firing_rates(self) -> Dict[str, Tensor]:
        """Mean firing rate of each spiking encoder that ran in the last forward pass."""
        return {source: torch.stack(rates).mean() for source, rates in self._rates.items()}

    def _classify(self, source: str, feat: Tensor, roi: Tensor, seen: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        """Class logits and BBA of one imaging source; adds its error on the regional measurements."""
        h = self.feat_norms[source](feat)
        if self.training and source in self.region_heads and seen is not None and bool(seen.any()):
            idx = self.targets[source]
            self._region_losses.append(F.mse_loss(self.region_heads[source](h)[seen], roi[:, idx][seen]))
        logits = self.heads[source](torch.cat([h, roi], dim=1))
        return logits, proba_to_bba(F.softmax(logits, dim=1), cap=cfg.EVIDENCE_CAP)

    def _masked_bba(self, source: str, volume: Tensor, encoder: nn.Module, present: Optional[Tensor],
                    roi: Optional[Tensor], seen: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        """Encode samples that have the volume; vacuous BBA elsewhere (avoids dummy zeros in BN).
        Returns the BBA and the class logits (separate training) or features (joint training)."""
        batch, device = volume.shape[0], volume.device
        empty = vacuous_bba(batch, device)
        mask = _as_mask(present, batch, device)
        feats = volume.new_zeros(batch, cfg.NUM_CLASSES if self.separate else cfg.VIEW_FEAT_DIM)
        if not bool(mask.any()):
            return empty, feats
        idx = mask.nonzero(as_tuple=False).view(-1)
        view = F.interpolate(volume.index_select(0, idx), size=self.out_shape,
                             mode='trilinear', align_corners=False)
        feat = encoder(view)
        self._record_rate(source, encoder)
        if self.separate:
            roi = volume.new_zeros(batch, len(cfg.roi_cols(source))) if roi is None else roi
            feat, bba = self._classify(source, feat, roi[idx], None if seen is None else seen[idx])
        else:
            bba = getattr(self, f'ds_{source}')(feat)
        out = empty.clone()
        out[idx] = bba
        feats[idx] = feat
        return out, feats

    def forward(self, mri: Optional[Tensor] = None, clinical: Optional[Tensor] = None,
                pet: Optional[Tensor] = None, ct: Optional[Tensor] = None,
                has_pet: Optional[Tensor] = None, has_ct: Optional[Tensor] = None,
                mri_roi: Optional[Tensor] = None, pet_roi: Optional[Tensor] = None,
                ct_roi: Optional[Tensor] = None, roi_seen: Optional[Tensor] = None) -> Dict[str, Tensor]:
        named: List[Tuple[str, Tensor]] = []
        mri_feats, pet_feats, ct_feats, clin_feats = [], [], [], []
        batch = None
        device = None
        self._rates, self._region_losses = {}, []
        mri_seen, pet_seen, ct_seen = (None,) * 3 if roi_seen is None else roi_seen.unbind(1)

        if self.use_mri:
            assert mri is not None and mri.numel() > 0, "MRI volume is required."
            batch, device = mri.shape[0], mri.device
            assert not self.n_roi or (mri_roi is not None and mri_roi.shape[1] == self.n_roi), \
                f"MRI source needs {self.n_roi} FreeSurfer volumes (mri_roi)."
            for i, name in enumerate(self.view_names):
                view = extract_view(mri, self.views[name], self.out_shape)
                encoder = self.shared_encoder if self.shared_encoder is not None else self.encoders[name]
                feat = encoder(view)
                self._record_rate('mri', encoder)
                if not self.separate:
                    if self.n_roi and i == 0:
                        feat = torch.cat([feat, mri_roi], dim=1)
                    named.append((name, self.ds_layers[name](feat)))
                mri_feats.append(feat)
            if self.separate:
                roi = mri.new_zeros(batch, 0) if mri_roi is None else mri_roi
                logits, bba = self._classify('mri', torch.cat(mri_feats, dim=1), roi, mri_seen)
                mri_feats = [logits]
                named.append(('mri', bba))
        if self.use_pet:
            assert pet is not None and pet.numel() > 0, "PET volume is required."
            batch, device = pet.shape[0], pet.device
            bba, feat = self._masked_bba('pet', pet, self.pet_encoder, has_pet, pet_roi, pet_seen)
            pet_feats.append(feat)
            named.append(('pet', bba))
        if self.use_ct:
            assert ct is not None and ct.numel() > 0, "CT volume is required."
            batch, device = ct.shape[0], ct.device
            bba, feat = self._masked_bba('ct', ct, self.ct_encoder, has_ct, ct_roi, ct_seen)
            ct_feats.append(feat)
            named.append(('ct', bba))
        if self.use_clinical:
            assert clinical is not None and clinical.numel() > 0, "Clinical features required."
            batch, device = clinical.shape[0], clinical.device
            if self.uses_ensemble:
                proba = self.clinical_encoder(clinical)
                clin_feats.append(proba)
                cap = cfg.CLINICAL_EVIDENCE_CAP_STANDALONE if self.sources == {'clinical'} else cfg.EVIDENCE_CAP
                named.append(('clinical', proba_to_bba(proba, cap=cap)))
            else:
                feat = self.clinical_encoder(clinical)
                clin_feats.append(feat)
                named.append(('clinical', self.ds_clinical(feat)))
        assert named, "No evidence sources active — check cfg.ABLATION / USE_CLINICAL."

        n_present = torch.zeros(batch, device=device)
        if self.use_mri:
            n_present = n_present + 1
        if self.use_pet:
            n_present = n_present + _as_mask(has_pet, batch, device).to(n_present.dtype)
        if self.use_ct:
            n_present = n_present + _as_mask(has_ct, batch, device).to(n_present.dtype)
        if self.use_clinical:
            n_present = n_present + 1

        discounted = self._discount(named, n_present)
        view_set = set(self.view_names)
        view_bbas = [b for n, b in discounted if n in view_set]
        rest = [b for n, b in discounted if n not in view_set]
        if view_bbas:
            folded, kmax, ksum, flag, gate, breakdown = self._fold(view_bbas)
            chain = [folded] + rest
            if rest:
                m, kmax2, ksum2, flag2, gate2, breakdown = self._fold(chain)
                kmax, ksum = torch.maximum(kmax, kmax2), ksum + ksum2
                flag, gate = flag | flag2, torch.maximum(gate, gate2)
            else:
                m = folded
        else:
            m, kmax, ksum, flag, gate, breakdown = self._fold(rest)

        bel, pl = compute_belief_plausibility(m)
        betp = pignistic_probability(m)

        if self.separate:
            alone = mri_feats + pet_feats + ct_feats + clin_feats
            decision, blend = betp, torch.zeros_like(kmax).unsqueeze(1)
            if self.sources == {'clinical'}:
                decision, aux_logits = alone[0], torch.log(alone[0].clamp(min=1e-8))
            else:                   # one imaging source in training, or the frozen fusion
                aux_logits = alone[0] if len(alone) == 1 else torch.log(betp.clamp(min=1e-8))
        else:
            aux_feats = clin_feats if self.aux_clinical_only else mri_feats + pet_feats + ct_feats + clin_feats
            aux_logits = self.aux_head(torch.cat(aux_feats, dim=1))
            blend = self._blend(kmax)
            decision = (1.0 - blend) * betp + blend * F.softmax(aux_logits, dim=1)

        return {
            **({'region_loss': torch.stack(self._region_losses).mean()} if self._region_losses else {}),
            'm_fused': m, 'bel': bel, 'pl': pl, 'betp': betp,
            'decision': decision, 'pred': decision.argmax(dim=1),
            'uncertainty': (pl - bel).mean(dim=1),
            'K': kmax, 'K_sum': ksum, 'K_breakdown': breakdown,
            'conflict_flag': flag, 'conflict_gate': gate,
            'decision_blend': blend.squeeze(1), 'aux_logits': aux_logits,
            'train_mask': self._train_mask(batch, device, has_pet, has_ct),
        }
