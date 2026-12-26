"""ImageNet-pretrained 2.5D multi-slice MRI encoder.

Slices a 3-D view crop along the axial axis, embeds each slice with a pretrained ResNet18,
and pools slice embeddings with learned attention into one ``(B, out_dim)`` feature vector —
the same contract as ``MODULE.SNNModule.SNN3DEncoder``, so it plugs into ``FusionModule``'s
MRI branch / ``DSEvidenceLayer`` without changing Dempster–Shafer fusion.
"""
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch import Tensor

from config import cfg


class SliceAttentionPool(nn.Module):
    """Attention-weighted mean over the slice axis (attention-MIL pooling)."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, S, in_dim)
        weights = torch.softmax(self.score(x).squeeze(-1), dim=1)
        return (x * weights.unsqueeze(-1)).sum(dim=1)


class Pretrained2p5DEncoder(nn.Module):
    """Axial multi-slice ResNet18 + attention pooling.

    Input:  ``(B, in_ch, D, H, W)`` — typically the same 64³ MTL crop the SNN sees.
            Only channel 0 is used (T1 intensity); extra channels are ignored.
    Output: ``(B, out_dim)``
    """

    def __init__(self, in_ch: int = 1, out_dim: int = cfg.VIEW_FEAT_DIM, slice_size: int = 224,
                 slice_stride: int = None, unfreeze_last_block: bool = None, dropout: float = 0.0):
        super().__init__()
        del in_ch, dropout  # accepted for factory parity with SNN3DEncoder; unused
        if slice_stride is None:
            slice_stride = int(getattr(cfg, 'PRETRAINED_2P5D_SLICE_STRIDE', 2))
        if unfreeze_last_block is None:
            unfreeze_last_block = bool(getattr(cfg, 'PRETRAINED_2P5D_UNFREEZE_LAST', True))

        backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
                                  backbone.layer1, backbone.layer2, backbone.layer3)
        self.last_block = backbone.layer4
        self.pool2d = backbone.avgpool
        feat_dim = backbone.fc.in_features  # 512

        self._unfreeze_last_block = unfreeze_last_block
        for p in self.stem.parameters():
            p.requires_grad = False
        for p in self.last_block.parameters():
            p.requires_grad = unfreeze_last_block

        self.slice_size = slice_size
        self.slice_stride = max(int(slice_stride), 1)
        self.attn = SliceAttentionPool(feat_dim)
        self.norm = nn.LayerNorm(feat_dim)
        self.proj = nn.Linear(feat_dim, out_dim)
        self.register_buffer('norm_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('norm_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def finetune_parameters(self) -> Iterator[nn.Parameter]:
        """Parameters that may be trained / frozen by the trainer — never the ImageNet stem."""
        if self._unfreeze_last_block:
            yield from self.last_block.parameters()
        yield from self.attn.parameters()
        yield from self.norm.parameters()
        yield from self.proj.parameters()

    def train(self, mode: bool = True) -> 'Pretrained2p5DEncoder':
        """Keep the backbone in eval mode so BatchNorm uses its ImageNet statistics; otherwise the
        'frozen' stem normalises by the slices of one subject and its running stats drift."""
        super().train(mode)
        self.stem.eval()
        self.last_block.eval()
        return self

    def _slices(self, volume: Tensor) -> Tensor:
        """``(B, C, D, H, W) -> (B, S, 3, slice_size, slice_size)``, ImageNet-normalised."""
        b, _, d, h, w = volume.shape
        idx = torch.arange(0, d, self.slice_stride, device=volume.device)
        x = volume[:, 0].index_select(1, idx)  # (B, S, H, W) — T1 only
        s = x.shape[1]
        x = x.reshape(b * s, 1, h, w)
        x = F.interpolate(x, size=(self.slice_size, self.slice_size), mode='bilinear', align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.norm_mean) / self.norm_std
        return x.reshape(b, s, 3, self.slice_size, self.slice_size)

    def forward(self, mri_view: Tensor) -> Tensor:
        b = mri_view.shape[0]
        slices = self._slices(mri_view)
        s = slices.shape[1]
        flat = slices.reshape(b * s, 3, self.slice_size, self.slice_size)
        with torch.autocast(flat.device.type, enabled=flat.is_cuda):
            feats = self.last_block(self.stem(flat))
        feats = self.pool2d(feats.float()).flatten(1)
        feats = feats.reshape(b, s, -1)
        return self.proj(self.norm(self.attn(feats)))
