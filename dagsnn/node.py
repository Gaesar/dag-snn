"""The building blocks of the backbone, following CogniSNN (Huang et al., 2025; see the
``conv3x3``, ``SEWBlock``, ``Pooling_Unit`` and ``Model`` of its ClassificationTask/smodel.py).

Every conv-BN-LIF is a ``MaskedConvBNLIF`` (so channels can be
selected and frozen per task), and the LIF neurons have a fixed time constant instead of a
learnable one (a learnable tau belongs to a whole layer, so a later task would change how the
frozen channels of earlier tasks behave). Max pooling preserves binary spikes.
"""
import torch
import torch.nn as nn

from .layers import MaskedConvBNLIF


class TimePool(nn.Module):
    """A 2d pooling layer for ``[T, B, C, H, W]`` input: it is applied to every time step."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def forward(self, x):
        time_steps, batch = x.shape[0], x.shape[1]
        out = self.pool(x.flatten(0, 1))
        return out.reshape(time_steps, batch, *out.shape[1:])


class ConvNode(nn.Module):
    """One node of the graph: two conv-BN-LIF triplets joined by an OR residual (CogniSNN's SEWBlock).

        a = LIF1(BN1(conv1(x)))          b = LIF2(BN2(conv2(a)))
        out = a + b - a * b              (= 1 - (1 - a) (1 - b): the OR of the two spike trains)

    The selections of the task make ``a`` and ``b`` 0 or 1 per channel, so ``out`` is a spike
    train again.  A ``TimePool`` after the node turns it into CogniSNN's ``Pooling_Unit``.
    """

    def __init__(self, dim, pool=None, backend="torch"):
        super().__init__()
        self.conv1 = MaskedConvBNLIF(nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False), backend=backend)
        self.conv2 = MaskedConvBNLIF(nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False), backend=backend)
        self.pool = pool

    def forward(self, x):
        identity = self.conv1(x)
        out = self.conv2(identity)
        out = identity + out - identity * out
        return out if self.pool is None else self.pool(out)


def build_stem(in_channels, dim, backend="torch"):
    """32x32 image -> 16x16 feature map with ``dim`` channels: one conv-BN-LIF triplet followed by
    max pooling to preserve spikes)."""
    return nn.Sequential(
        MaskedConvBNLIF(nn.Conv2d(in_channels, dim, kernel_size=3, padding=1, bias=False), backend=backend),
        TimePool(nn.MaxPool2d(2)),
    )
