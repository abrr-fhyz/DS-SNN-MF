"""Pretrained 2.5D MRI encoder wiring into DSSNMMF."""
import torch

from config import cfg
from MODULE.FusionModule import DSSNMMF
from MODULE.Imaging2p5D import Pretrained2p5DEncoder
from MODULE.TrainerModule import set_imaging_encoders_trainable


def test_pretrained_2p5d_forward_and_stem_stays_frozen(monkeypatch):
    monkeypatch.setattr(cfg, 'MRI_ENCODER', 'pretrained_2p5d')
    monkeypatch.setattr(cfg, 'ABLATION', 'mri')
    monkeypatch.setattr(cfg, 'PRETRAINED_2P5D_SLICE_STRIDE', 8)  # fewer slices for speed
    monkeypatch.setattr(cfg, 'SHARE_MRI_ENCODER', True)

    model = DSSNMMF()
    assert isinstance(model.shared_encoder, Pretrained2p5DEncoder)
    stem_ids = {id(p) for p in model.shared_encoder.stem.parameters()}
    assert all(not p.requires_grad for p in model.shared_encoder.stem.parameters())

    # Freeze then unfreeze imaging encoders — stem must remain frozen.
    set_imaging_encoders_trainable(model, False)
    set_imaging_encoders_trainable(model, True)
    assert all(not p.requires_grad for p in model.shared_encoder.stem.parameters())
    assert any(p.requires_grad for p in model.shared_encoder.finetune_parameters())
    assert all(id(p) not in stem_ids or not p.requires_grad
               for p in model.shared_encoder.finetune_parameters())

    mri = torch.rand(2, cfg.mri_in_channels(), *cfg.MRI_SHAPE)
    out = model(mri=mri, mri_roi=torch.zeros(len(mri), len(cfg.MRI_ROI_COLS)))
    assert out['m_fused'].shape == (2, 8)
    assert out['decision'].shape == (2, cfg.NUM_CLASSES)
    assert out['pred'].shape == (2,)


def test_snn_mri_encoder_still_selectable(monkeypatch):
    monkeypatch.setattr(cfg, 'MRI_ENCODER', 'snn')
    monkeypatch.setattr(cfg, 'ABLATION', 'mri')
    from MODULE.SNNModule import SNN3DEncoderV2
    model = DSSNMMF()
    assert isinstance(model.shared_encoder, SNN3DEncoderV2)
    assert isinstance(model.shared_encoder.stem.norm, torch.nn.BatchNorm3d)


def test_backbone_batchnorm_stays_frozen_in_training():
    encoder = Pretrained2p5DEncoder(slice_stride=8).train()
    before = encoder.stem[1].running_mean.clone()
    encoder(torch.rand(1, 1, 16, 16, 16))
    assert encoder.attn.training and torch.equal(encoder.stem[1].running_mean, before)
