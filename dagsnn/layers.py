"""Spiking layers with per-channel gains and per-channel freezing.

Every conv of the backbone is a ``MaskedConvBNLIF``, the triplet CogniSNN builds its nodes
from (its ``conv3x3``): conv (no bias) -> BatchNorm -> LIF, with two per-channel factors:

* the *selection* of the current task scales the spikes (ADR-SNN Eq. 9-10), so a channel
  that is not selected outputs exactly zero;
* no continuous strength is applied to either current or spikes.

Both are *views* of the tensors the meta-network computes, so gradients flow back to it.
The BatchNorm can be frozen channel by channel, so a channel that belongs to an earlier
task keeps computing exactly the same function.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from spikingjelly.activation_based import neuron


def make_lif(v_threshold=1.0, tau=2.0, backend="torch", v_reset=0.0):
    """Multi-step LIF neuron as CogniSNN uses it: tau = 2, hard reset to 0, detached reset.

    (Only the surrogate function of the gradient differs: we keep the default of the current
    spikingjelly neuron, ATan, instead of the Sigmoid of the legacy class CogniSNN imports.)
    """
    return neuron.LIFNode(step_mode="m", tau=tau, v_threshold=v_threshold, v_reset=v_reset,
                          detach_reset=True, backend=backend)


class ChannelBatchNorm(nn.Module):
    """BatchNorm over channels whose running statistics can be frozen channel by channel.

    With default flags it is numerically identical to ``nn.BatchNorm1d/2d``.  Two per-channel
    switches are set at the start of every task:

    * ``stat_update``: the running statistics of these channels follow the current batches;
    * ``stat_eval``: these channels are normalised with their *stored* running statistics
      even in training mode.  Used for channels that belong to earlier tasks: their weights
      are frozen, so their statistics must stay frozen too, otherwise earlier tasks would
      forget through the BatchNorm buffers alone.
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("stat_update", torch.ones(num_features, dtype=torch.bool))
        self.register_buffer("stat_eval", torch.zeros(num_features, dtype=torch.bool))
        self.any_stat_eval = False

    def set_flags(self, update, eval_normalisation):
        self.stat_update.copy_(update)
        self.stat_eval.copy_(eval_normalisation)
        self.any_stat_eval = bool(eval_normalisation.any().item())   # cached: no device sync in forward

    def _channel_view(self, x):
        return (1, -1) + (1,) * (x.dim() - 2)

    def forward(self, x):
        if x.dtype != self.weight.dtype:
            # mixed precision: the conv in front of us produced half precision, the
            # statistics are kept (and the normalisation is done) in single precision
            x = x.to(self.weight.dtype)
        if not self.training:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                False, self.momentum, self.eps)
        # Work on copies, then copy back only the channels that may move: F.batch_norm updates
        # its running-statistics arguments in place.
        running_mean = self.running_mean.clone()
        running_var = self.running_var.clone()
        out = F.batch_norm(x, running_mean, running_var, self.weight, self.bias,
                           True, self.momentum, self.eps)
        with torch.no_grad():
            self.running_mean.copy_(torch.where(self.stat_update, running_mean, self.running_mean))
            self.running_var.copy_(torch.where(self.stat_update, running_var, self.running_var))
        if self.any_stat_eval:
            out_eval = F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                    False, self.momentum, self.eps)
            out = torch.where(self.stat_eval.view(self._channel_view(x)), out_eval, out)
        return out


class MaskedConvBNLIF(nn.Module):
    """[T, B, C_in, *spatial] -> [T, B, C_out, *spatial].  ``conv`` must have no bias."""

    def __init__(self, conv, v_threshold=1.0, backend="torch"):
        super().__init__()
        if conv.bias is not None:
            raise ValueError("MaskedConvBNLIF needs a conv without a bias (the BN bias replaces it)")
        self.conv = conv
        self.bn = ChannelBatchNorm(conv.out_channels)
        self.lif = make_lif(v_threshold, backend=backend)
        self.register_buffer("used", torch.zeros(conv.out_channels, dtype=torch.bool))
        self.register_buffer("gain", torch.ones(conv.out_channels))   # used when no task gains are set
        self._gain = None        # set by GraphSNN.set_gains: a view into the selection of the task

    @property
    def out_channels(self):
        return self.conv.out_channels

    def free_channels(self):
        """Channels no earlier task has used: the ones a new task may train."""
        return ~self.used

    def begin_task(self):
        frozen = self.used
        self.bn.set_flags(~frozen, frozen)

    def mark_used(self, channel_mask):
        self.used |= channel_mask.to(torch.bool)

    def masked_params(self):
        """(parameter, trainable-row mask, is_conv_weight, view for broadcasting) for the trainer."""
        conv_weight = self.conv.weight
        return [
            (conv_weight, self.free_channels(), True, (-1,) + (1,) * (conv_weight.dim() - 1)),
            (self.bn.weight, self.free_channels(), False, (-1,)),
            (self.bn.bias, self.free_channels(), False, (-1,)),
        ]

    def forward(self, x):
        time_steps, batch = x.shape[0], x.shape[1]
        z = self.bn(self.conv(x.flatten(0, 1)))
        spikes = self.lif(z.reshape(time_steps, batch, self.out_channels, *z.shape[2:]))
        gain = self.gain if self._gain is None else self._gain
        return spikes * gain.view((1, 1, self.out_channels) + (1,) * (z.dim() - 2))
