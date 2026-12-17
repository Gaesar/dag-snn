"""The backbone: a random DAG whose nodes are the conv-BN-LIF units of CogniSNN.

CogniSNN supplies the graph and its wiring as well as the node (``ConvNode``).  All nodes
share the same resolution and width, so a merge is a binary OR of its inputs and
needs no projection.  Every edge and every channel can be switched off per task by the
meta-network.

Block numbering follows CogniSNN: block 0 is the input node (it reads the stem and halves the
resolution); block ``g + 1`` is graph node ``g``.  A graph node with several predecessors
receives their OR; a node with a single input (the input node, or one
predecessor) receives it unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MaskedConvBNLIF
from .node import ConvNode, TimePool, build_stem


class MultiHead(nn.Module):
    """One linear classifier per task, as in DSD-SNN (task-specific output synapses).

    ``task`` may be an int (all samples of the batch share a task) or a LongTensor with one
    task id per sample (joint training on mixed batches).
    """

    def __init__(self, n_tasks, dim, n_classes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_tasks, n_classes, dim))
        self.bias = nn.Parameter(torch.zeros(n_tasks, n_classes))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x, task):
        if torch.is_tensor(task):
            weight = self.weight[task]                                  # [B, n_classes, dim]
            logits = torch.bmm(x.unsqueeze(1), weight.transpose(1, 2)).squeeze(1)
            return logits + self.bias[task]
        return F.linear(x, self.weight[task], self.bias[task])


class GraphSNN(nn.Module):
    def __init__(self, spec, n_tasks, n_classes, T=4, dim=128, in_channels=3, backend="torch",
                 readout_norm=True):
        super().__init__()
        self.spec = spec
        self.T = T
        self.n_tasks = n_tasks
        self.n_classes = n_classes
        self.dim = dim
        self.n_blocks = spec.n_blocks                   # the input node + one block per graph node
        self.n_positions = self.n_blocks + 2            # stem, the blocks, the readout
        self.stem = build_stem(in_channels, dim, backend=backend)
        # the input node halves the resolution (CogniSNN's Pooling_Node); the graph nodes keep it
        self.nodes = nn.ModuleList([ConvNode(dim, pool=TimePool(nn.MaxPool2d(2)) if block == 0 else None,
                                             backend=backend) for block in range(self.n_blocks)])
        self.readout = MultiHead(n_tasks, dim, n_classes)
        # The pooled feature is a mean of sparse spikes, so it is tiny and every classifier
        # head would need thousands of steps to grow large enough logits.  Normalising it
        # gives the heads features of unit scale from the first step.  The normalisation has
        # no parameters and no statistics, so nothing of it can be forgotten between tasks.
        self.norm = nn.LayerNorm(dim, elementwise_affine=False) if readout_norm else None

        # ---- flat layout of everything the meta-network acts on ------------------------------
        # channels: the stem layer, then conv1 and conv2 of block 0, block 1, ... (registration order)
        self.masked = [(name, module) for name, module in self.named_modules()
                       if isinstance(module, MaskedConvBNLIF)]
        self.layer_sizes = [module.out_channels for _, module in self.masked]
        self.n_ch = sum(self.layer_sizes)
        self.layer_slices, offset = [], 0              # (first, last + 1) of a layer in the flat channel vector
        for module in self.masked_modules:
            self.layer_slices.append((offset, offset + module.out_channels))
            offset += module.out_channels
        # which masked layer plays which role: the stem layer, then conv1 / conv2 of every node
        self.stem_layer = None
        self.block_layers = [{} for _ in range(self.n_blocks)]
        for index, (name, _) in enumerate(self.masked):
            parts = name.split(".")
            if parts[0] == "stem":
                self.stem_layer = index
            else:
                self.block_layers[int(parts[1])][parts[2]] = index
        self.pos_ch_slice = [(0, 0)] * self.n_positions
        offset = 0
        for name, module in self.masked:
            end = offset + module.out_channels
            position = self.position_of(name)
            start = self.pos_ch_slice[position][0] if self.pos_ch_slice[position][1] else offset
            self.pos_ch_slice[position] = (start, end)   # the layers of one position are contiguous
            offset = end

        # edges: the in-edges of every graph node that has predecessors, then the readout edges
        self.gated_nodes = spec.gated_nodes()
        self.edge_sizes = spec.edge_groups()
        self.n_e = sum(self.edge_sizes)
        self.pos_edge_slice = [(0, 0)] * self.n_positions
        offset = 0
        for node in self.gated_nodes:
            self.pos_edge_slice[node + 2] = (offset, len(spec.preds[node]))
            offset += len(spec.preds[node])
        self.pos_edge_slice[-1] = (offset, len(spec.sinks))      # the last position is the readout
        self.readout_edge_offset = offset
        self.register_buffer("edge_gain", torch.ones(self.n_e))   # used when no task gains are set
        self._edge_gain = None        # set by set_gains: the tensor the meta-network computed
        self._make_plan([True] * self.n_e)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def block_of(layer_name):
        """Index of the block a masked layer belongs to (0 = input node), or None for the stem."""
        return None if layer_name.split(".")[0] == "stem" else int(layer_name.split(".")[1])

    @classmethod
    def position_of(cls, layer_name):
        """Router position: 0 = stem, 1 + block for the blocks."""
        return 0 if cls.block_of(layer_name) is None else 1 + cls.block_of(layer_name)

    def edge_offset(self, node):
        return self.pos_edge_slice[node + 2][0]

    @property
    def masked_modules(self):
        return [module for _, module in self.masked]

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def backbone_parameter_count(self):
        """Parameters of the masked conv/BN layers (the classifier heads are not counted)."""
        return sum(module.out_channels * (module.conv.weight[0].numel() + 2)
                   for module in self.masked_modules)

    def _make_plan(self, edge_active):
        """Which blocks and edges stay when the edge gains are hard 0/1 (``edge_active`` is a python list)."""
        spec = self.spec
        consumers = [[] for _ in range(spec.n)]
        for node in self.gated_nodes:
            for k, src in enumerate(spec.preds[node]):
                consumers[src].append((node, k))
        alive = [True] + [False] * spec.n              # the input node always runs
        for k, sink in enumerate(spec.sinks):
            alive[sink + 1] = alive[sink + 1] or edge_active[self.readout_edge_offset + k]
        for node in reversed(range(spec.n)):
            block = node + 1
            if not alive[block]:
                for consumer, k in consumers[node]:
                    if alive[consumer + 1] and edge_active[self.edge_offset(consumer) + k]:
                        alive[block] = True
                        break
        self.plan = {
            "alive": alive,
            "preds": {node: [k for k in range(len(spec.preds[node]))
                             if edge_active[self.edge_offset(node) + k]] for node in self.gated_nodes},
            "sinks": [k for k in range(len(spec.sinks)) if edge_active[self.readout_edge_offset + k]],
        }
        return self.plan

    @staticmethod
    def _edge_flags(edge_vector):
        return [bool(value) for value in edge_vector.detach().cpu().tolist()]

    def set_gains(self, sel_ch, sel_e, hard=False):
        """Training keeps all branches for STE gradients; eval skips unreachable blocks."""
        offset = 0
        for module in self.masked_modules:
            end = offset + module.out_channels
            module._gain = sel_ch[offset:end]
            offset = end
        self._edge_gain = sel_e
        if hard:
            self._make_plan(self._edge_flags(self.edge_gain if sel_e is None else sel_e))

    def set_full_gains(self):
        """Every channel and edge active with gain one (fine-tuning / joint training)."""
        for module in self.masked_modules:
            module._gain = None
        self._edge_gain = None
        self._make_plan([True] * self.n_e)

    @staticmethod
    def _aggregate(pairs):
        """Differentiable Boolean OR, including gradients to inactive STE gates."""
        if len(pairs) == 1:
            return pairs[0][0]
        return 1 - torch.stack([1 - value * gate for value, gate in pairs]).prod(0)

    # ------------------------------------------------------------------ forward
    def forward(self, x, task, hard=False, features=False):
        """x: [B, C, H, W] static image -> logits of the task's classifier [B, n_classes]."""
        spec = self.spec
        edge_gain = self.edge_gain if self._edge_gain is None else self._edge_gain
        x = x.unsqueeze(0).expand((self.T,) + tuple(x.shape))      # direct encoding: repeat over T
        out = [None] * self.n_blocks
        out[0] = self.nodes[0](self.stem(x))                       # the input node reads the stem
        for node in range(spec.n):
            block = node + 1
            if hard and not self.plan["alive"][block]:
                continue
            preds = spec.preds[node]
            if not preds:
                aggregated = out[0]                                # a source node reads the input node
            else:
                kept = self.plan["preds"][node] if hard else range(len(preds))
                offset = self.edge_offset(node)
                aggregated = self._aggregate(
                    [(out[preds[k] + 1], edge_gain[offset + k]) for k in kept])
            out[block] = self.nodes[block](aggregated)
        kept = self.plan["sinks"] if hard else range(len(spec.sinks))
        aggregated = self._aggregate(
            [(out[spec.sinks[k] + 1], edge_gain[self.readout_edge_offset + k]) for k in kept])
        feature = aggregated.flatten(3).mean(3).mean(0)     # mean over positions, then over time
        if self.norm is not None:
            feature = self.norm(feature)
        return feature if features else self.readout(feature, task)

    # ------------------------------------------------------------------ task bookkeeping
    def begin_task(self):
        for module in self.masked_modules:
            module.begin_task()

    def input_activity(self, channel_mask, plan):
        """Which input channels of every masked layer carry a signal under one task's hard selection.

        Only the wiring is evaluated, without data: an input channel of a layer is active
        when a layer that produces it is selected.  ``channel_mask`` must already be the
        corrected mask (the channels of nodes outside every active path dropped).
        Returns ``active[layer index]``: a boolean vector over the input channels of the layer.
        """
        channel_mask = channel_mask.to(torch.bool)

        def selected(layer):
            start, end = self.layer_slices[layer]
            return channel_mask[start:end]

        active = {}
        active[self.stem_layer] = channel_mask.new_ones(self.masked_modules[self.stem_layer].conv.in_channels)
        stem_out = selected(self.stem_layer)
        out = [None] * self.n_blocks
        for block in range(self.n_blocks):
            if not plan["alive"][block]:
                continue
            if not block:                                 # the input node reads the stem
                stream = stem_out.clone()
            elif self.spec.preds[block - 1]:              # otherwise a node reads its kept in-edges ...
                sources = [out[self.spec.preds[block - 1][k] + 1] for k in plan["preds"][block - 1]]
                stream = sources[0].clone()
                for source in sources[1:]:
                    stream |= source
            else:                                        # ... or the input node when it has none
                stream = out[0].clone()
            role = self.block_layers[block]
            active[role["conv1"]] = stream                # the first triplet reads the input of the node
            active[role["conv2"]] = selected(role["conv1"])   # the second one reads the first
            # OR residual: there is no path around the node, so its output is its own two layers
            out[block] = selected(role["conv1"]) | selected(role["conv2"])
        return active

    def finalize_task(self, channel_mask, edge_mask):
        """Record what the task used: drop the channels of nodes outside its active paths, freeze the rest.

        A channel that becomes frozen here keeps only the input channels it could learn
        from: the weights to inputs that were switched off for this task were never trained
        (their input was zero), so they are set to zero.  That does not change what the
        channel computes for this task, and it keeps later tasks -- who switch other inputs
        on -- from feeding random, untrained weights into it.

        Returns the corrected channel mask (a bool tensor) and a small statistics dict.
        """
        with torch.no_grad():
            channel_mask = channel_mask.to(torch.bool).clone()
            plan = self._make_plan(self._edge_flags(edge_mask))
            stats = {"new_channels": 0, "reused_channels": 0, "active_channels": 0,
                     "backbone_params_active": 0}
            for index, (name, _) in enumerate(self.masked):
                block = self.block_of(name)
                if block is not None and not plan["alive"][block]:
                    start, end = self.layer_slices[index]
                    channel_mask[start:end] = False        # outside every active path: not used
            active = self.input_activity(channel_mask, plan)
            for index, (name, module) in enumerate(self.masked):
                start, end = self.layer_slices[index]
                selected = channel_mask[start:end]
                fresh = selected & ~module.used
                stats["new_channels"] += int(fresh.sum())
                stats["reused_channels"] += int(selected.sum()) - int(fresh.sum())
                stats["active_channels"] += int(selected.sum())
                stats["backbone_params_active"] += int(selected.sum()) * (module.conv.weight[0].numel() + 2)
                if bool(fresh.any()):
                    self._prune_untrained_inputs(module, fresh, active[index])
                module.mark_used(selected)
        stats.update({
            "channels_total": self.n_ch,
            "active_channel_ratio": stats["active_channels"] / max(1, self.n_ch),
            "active_edges": int(edge_mask.sum()),
            "total_edges": self.n_e,
            "alive_graph_nodes": sum(plan["alive"][1:]),
            "graph_nodes": self.spec.n,
            "backbone_params_total": self.backbone_parameter_count(),
        })
        return channel_mask, stats

    @staticmethod
    def _prune_untrained_inputs(module, fresh, input_active):
        """Set the weights of the freshly frozen channels to their inactive inputs to zero."""
        rows = fresh.nonzero(as_tuple=True)[0]
        columns = (~input_active).nonzero(as_tuple=True)[0]
        if rows.numel() and columns.numel():
            module.conv.weight.data[rows.unsqueeze(1), columns] = 0.0

    def used_channel_ratio(self):
        counts = [int(module.used.sum()) for module in self.masked_modules]
        return sum(counts) / max(1, self.n_ch)
