"""The repaired spiking encoder. The code lives in ``MODULE.SNNModule``, because the pipeline uses it.
Same width, depth and parameter budget as the old ``SNN3DEncoder``.

What changed, and why (each change is a flag, so ``run_memorize.py`` can switch it off again):

``static_stem``   The input is identical at every step, so conv+norm of the stem runs once and its
                  current is reused. Same maths, one quarter of the MACs, much faster.
``readout``       'membrane': the last layer is a non-spiking leaky integrator whose real-valued
                  potential is read out. 'spike': average firing rate, as in the old encoder.
``pool``          Output grid of the readout. 1 = global average (old encoder). GroupNorm already
                  forces each scan's channel mean to ~0, so a global average throws most of the
                  signal away; a 2^3 grid keeps coarse location (left/right, front/back).
``norm``          'bn': BatchNorm, scaled to the firing threshold (tdBN, Zheng et al. 2021). It keeps
                  scan-to-scan amplitude and folds into the conv weights at inference.
                  'gn': GroupNorm, as in the old encoder.
``shortcut``      'membrane': residual added to the current before the neuron, so every conv input
                  stays binary (MS-ResNet, Hu et al. 2021). 'spike': SEW-ADD, as in the old encoder, which
                  sends values of 0/1/2 to the next conv.

``spiking=False, T=1`` gives the matching CNN: same layers and fixes, ReLU instead of PLIF neurons.
"""
from MODULE.SNNModule import SNN3DEncoderV2, SpikeLayer  # noqa: F401


def production_like(**kw) -> SNN3DEncoderV2:
    """V2 code path with every choice of the old encoder switched back on (only the stem is cached)."""
    return SNN3DEncoderV2(**{**dict(readout='spike', pool=1, norm='gn', shortcut='spike'), **kw})
