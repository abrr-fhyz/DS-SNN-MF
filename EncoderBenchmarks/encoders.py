"""Three MRI encoder architectures benchmarked against the production ``SNN3DEncoder``
(``MODULE.SNNModule.SNN3DEncoder``, imported unmodified by the ``run_*.py`` scripts):

1. ``CNN3DEncoder``       -- the same stem/downsample/residual macro-architecture and channel
                              widths as ``SNN3DEncoder``, but plain Conv3d+GroupNorm+ReLU in a
                              single forward pass (no PLIF neurons, no T-step loop). The direct
                              "remove the spiking part, keep everything else" control.
2. ``calibrate_and_convert`` + ``SpikingIFEncoder`` -- converts a *trained* ``CNN3DEncoder`` into
                              a calibrated, Bernoulli-rate-coded integrate-and-fire spiking
                              network (standard ANN-to-SNN conversion).
3. ``Pretrained2p5DEncoder`` -- re-exported from ``MODULE.Imaging2p5D`` (production copy).

All three expose ``forward(x) -> (B, cfg.VIEW_FEAT_DIM)`` so they plug into the same
``EncoderBenchmarks.common.EncoderClassifier`` head.
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from config import cfg
from EncoderBenchmarks.common import IMAGING_DROPOUT
from MODULE.Imaging2p5D import Pretrained2p5DEncoder, SliceAttentionPool  # noqa: F401 — re-export
from MODULE.SNNModule import _group_norm as group_norm

# ──────────────────────────────────────────────────────────────
# 1. Plain CNN3D -- the non-spiking control for SNN3DEncoder
# ──────────────────────────────────────────────────────────────

class CNNResBlock3D(nn.Module):
    """Plain residual block mirroring ``MODULE.SNNModule.SEWResBlock3D`` with ReLU instead of
    PLIF neurons: ``y = ReLU(GN(conv2(ReLU(GN(conv1(x)))))) + x``."""

    def __init__(self, ch: int, kernel: int = 3):
        super().__init__()
        p = kernel // 2
        self.conv1 = nn.Conv3d(ch, ch, kernel, padding=p, bias=False)
        self.norm1 = group_norm(ch)
        self.conv2 = nn.Conv3d(ch, ch, kernel, padding=p, bias=False)
        self.norm2 = group_norm(ch)

    def forward(self, x: Tensor) -> Tensor:
        h = F.relu(self.norm1(self.conv1(x)))
        h = F.relu(self.norm2(self.conv2(h)))
        return h + x


class CNNDown3D(nn.Module):
    """Plain counterpart of ``MODULE.SNNModule.SpikeDown3D``: stride-2 Conv -> GN -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel, stride=2, padding=kernel // 2, bias=False)
        self.norm = group_norm(out_ch)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.norm(self.conv(x)))


class CNN3DEncoder(nn.Module):
    """Plain-CNN counterpart to ``MODULE.SNNModule.SNN3DEncoder``: identical
    stem -> downsample -> residual-stage -> pool -> head macro-architecture and channel widths,
    but Conv3d+GroupNorm+ReLU in one forward pass -- no PLIF neurons, no surrogate gradient, no
    T-step loop. Same ``kaiming_normal_`` init as the SNN encoder for a fair comparison.

    Input:  (B, in_ch, D, H, W)
    Output: (B, out_dim)
    """

    def __init__(self, in_ch: int = 1, channels: Tuple[int, ...] = cfg.ENCODER_CHANNELS,
                out_dim: int = cfg.VIEW_FEAT_DIM, dropout: float = IMAGING_DROPOUT,
                blocks_per_stage: int = cfg.SNN_BLOCKS_PER_STAGE):
        super().__init__()
        stem_ch = channels[0]
        self.stem_conv = nn.Conv3d(in_ch, stem_ch, 3, padding=1, bias=False)
        self.stem_norm = group_norm(stem_ch)

        self.downs = nn.ModuleList()
        self.stages = nn.ModuleList()
        prev = stem_ch
        for ch in channels:
            self.downs.append(CNNDown3D(prev, ch))
            self.stages.append(nn.ModuleList([CNNResBlock3D(ch) for _ in range(blocks_per_stage)]))
            prev = ch

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.feat_bn = nn.LayerNorm(prev)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(prev, out_dim)
        self._init_conv_weights()

    def _init_conv_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x: Tensor) -> Tensor:
        h = F.relu(self.stem_norm(self.stem_conv(x)))
        for down, stage in zip(self.downs, self.stages):
            h = down(h)
            for block in stage:
                h = block(h)
        f = self.pool(h).flatten(1)
        f = self.feat_bn(f)
        return self.proj(self.dropout(f))


# ──────────────────────────────────────────────────────────────
# 2. ANN-to-SNN conversion: calibrated, Bernoulli rate-coded IF network
# ──────────────────────────────────────────────────────────────

class IFNeuron(nn.Module):
    """Stateless integrate-and-fire neuron with a fixed (non-learnable) threshold set during
    calibration: no decay, hard reset (``mem -= threshold`` on spike). Unlike ``PLIFNeuron``
    (learnable per-channel decay/threshold, trained end-to-end with a surrogate gradient), this
    neuron's parameters are never trained -- they're copied/calibrated from an already-trained
    ``CNN3DEncoder``."""

    def forward(self, x: Tensor, threshold: Tensor, mem: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if mem is None:
            mem = torch.zeros_like(x)
        mem = mem + x
        spike = (mem >= threshold).float()
        mem = mem - spike * threshold
        return spike, mem


class SpikingDown3D(nn.Module):
    """Calibrated counterpart of ``SpikeDown3D``: Conv -> GN -> IFNeuron(fixed threshold). The
    conv/GN weights are the *same objects* as the source ``CNNDown3D``'s (copied unchanged)."""

    def __init__(self, conv: nn.Conv3d, norm: nn.Module):
        super().__init__()
        self.conv, self.norm, self.lif = conv, norm, IFNeuron()
        self.register_buffer('threshold', torch.tensor(1.0))

    def forward(self, x: Tensor, mem: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        return self.lif(self.norm(self.conv(x)), self.threshold, mem)


class SpikingResBlock3D(nn.Module):
    """Calibrated counterpart of ``SEWResBlock3D`` (SEW-ADD residual with IF neurons instead of
    PLIF)."""

    def __init__(self, conv1: nn.Conv3d, norm1: nn.Module, conv2: nn.Conv3d, norm2: nn.Module):
        super().__init__()
        self.conv1, self.norm1, self.lif1 = conv1, norm1, IFNeuron()
        self.conv2, self.norm2, self.lif2 = conv2, norm2, IFNeuron()
        self.register_buffer('threshold1', torch.tensor(1.0))
        self.register_buffer('threshold2', torch.tensor(1.0))

    def forward(self, x: Tensor, mems: Optional[List[Optional[Tensor]]] = None):
        if mems is None:
            mems = [None, None]
        s1, mems[0] = self.lif1(self.norm1(self.conv1(x)), self.threshold1, mems[0])
        s2, mems[1] = self.lif2(self.norm2(self.conv2(s1)), self.threshold2, mems[1])
        return s2 + x, mems


class SpikingIFEncoder(nn.Module):
    """Calibrated rate-coded spiking version of a trained ``CNN3DEncoder``.

    Conv3d/GroupNorm weights are shared verbatim with the trained ANN (``calibrate_and_convert``
    builds this with the *same* module objects, never copies); every ReLU site is replaced by an
    ``IFNeuron`` whose firing threshold is the calibration-set percentile of that site's
    pre-activation. GroupNorm is a per-sample, data-dependent normalisation (unlike BatchNorm it
    has no fixed running statistics), so it can't be folded into the conv weights the way
    BatchNorm-based conversions usually do -- keeping it unchanged and calibrating thresholds
    instead sidesteps that.

    The input is true Bernoulli rate-coded (``spike = Bernoulli(p=clamp(x, 0, 1))``) at every one
    of ``T`` timesteps -- real rate coding, unlike the production pipeline's unused
    ``SNN_INPUT_CODING='bernoulli'`` option, which this implementation mirrors but is the first
    place in the codebase it's actually exercised. The encoder runs for ``T`` steps and
    mean-pools the resulting feature vector, which then goes through the *same* ``feat_bn``/
    ``proj`` (and, in turn, the same external classifier head) the ANN was trained with.
    """

    def __init__(self, cnn: CNN3DEncoder, T: int = 8):
        super().__init__()
        self.T = T
        self.stem_conv, self.stem_norm = cnn.stem_conv, cnn.stem_norm
        self.stem_lif = IFNeuron()
        self.register_buffer('stem_threshold', torch.tensor(1.0))

        self.downs = nn.ModuleList(SpikingDown3D(d.conv, d.norm) for d in cnn.downs)
        self.stages = nn.ModuleList(
            nn.ModuleList(SpikingResBlock3D(b.conv1, b.norm1, b.conv2, b.norm2) for b in stage)
            for stage in cnn.stages)

        self.pool, self.feat_bn = cnn.pool, cnn.feat_bn
        self.dropout, self.proj = cnn.dropout, cnn.proj

    @staticmethod
    def _encode_step(x: Tensor) -> Tensor:
        return torch.bernoulli(x.clamp(0.0, 1.0))

    def forward(self, x: Tensor) -> Tensor:
        stem_mem: Optional[Tensor] = None
        down_mems: List[Optional[Tensor]] = [None] * len(self.downs)
        stage_mems: List[List[List[Optional[Tensor]]]] = [[[None, None] for _ in stage] for stage in self.stages]

        step_feats: List[Tensor] = []
        for _ in range(self.T):
            h = self._encode_step(x)
            h, stem_mem = self.stem_lif(self.stem_norm(self.stem_conv(h)), self.stem_threshold, stem_mem)
            for i, (down, stage) in enumerate(zip(self.downs, self.stages)):
                h, down_mems[i] = down(h, down_mems[i])
                for j, block in enumerate(stage):
                    h, stage_mems[i][j] = block(h, stage_mems[i][j])
            step_feats.append(self.pool(h).flatten(1))

        f = torch.stack(step_feats, dim=0).mean(dim=0)
        f = self.feat_bn(f)
        return self.proj(self.dropout(f))


@torch.no_grad()
def calibrate_and_convert(cnn: CNN3DEncoder, calibration_loader: DataLoader, device: torch.device,
                          T: int = 8, percentile: float = 99.9, max_batches: int = 8,
                          max_samples_per_site: int = 50_000) -> SpikingIFEncoder:
    """Rueckauer-style activation-percentile threshold calibration.

    ``cnn`` must already be trained. Runs up to ``max_batches`` calibration batches through it,
    recording a bounded random subsample of every ReLU site's pre-activation values (bounded so
    ``torch.quantile`` stays within its element-count limits regardless of volume size), then
    sets each ``IFNeuron``'s threshold to the ``percentile``-th value at its site.
    """
    cnn.eval().to(device)
    converted = SpikingIFEncoder(cnn, T=T).to(device)

    sites = [(converted, 'stem_threshold', cnn.stem_norm)]
    for i, down in enumerate(cnn.downs):
        sites.append((converted.downs[i], 'threshold', down.norm))
    for i, stage in enumerate(cnn.stages):
        for j, block in enumerate(stage):
            sites.append((converted.stages[i][j], 'threshold1', block.norm1))
            sites.append((converted.stages[i][j], 'threshold2', block.norm2))

    recordings = {id(src): [] for _, _, src in sites}
    handles = []
    for _, _, src in sites:
        store = recordings[id(src)]

        def _hook(module, inp, out, store=store):
            flat = out.detach().clamp(min=0.0).flatten()
            if flat.numel() > max_samples_per_site:
                idx = torch.randperm(flat.numel(), device=flat.device)[:max_samples_per_site]
                flat = flat[idx]
            store.append(flat.cpu())

        handles.append(src.register_forward_hook(_hook))

    for b, batch in enumerate(calibration_loader):
        if b >= max_batches:
            break
        cnn(batch['mri_view'].to(device))
    for h in handles:
        h.remove()

    for owner, name, src in sites:
        values = torch.cat(recordings[id(src)])
        thr = torch.quantile(values, percentile / 100.0).clamp(min=1e-3)
        getattr(owner, name).copy_(thr)

    return converted


# Pretrained2p5DEncoder / SliceAttentionPool live in MODULE.Imaging2p5D (imported above).
