"""Structural and event estimates, per image. No hardware power claims."""

import torch


def effective(model, ch, edge):
    live = model.plan["alive"]
    rows = [True] + [b for b in live for _ in range(2)]
    groups = [live[i + 1] for i in model.gated_nodes] + [True]
    flags = [v for v, n in zip(groups, model.edge_sizes) for _ in range(n)]
    return (ch.view(-1, model.dim) & ch.new_tensor(rows)[:, None]).flatten(), edge & edge.new_tensor(
        flags
    )


class Meter:
    def __init__(self, model, ch):
        self.model = model
        self.inputs = model.input_activity(ch, model.plan)
        self.outputs = ch.view(-1, model.dim).sum(1).tolist()
        self.stats = {}
        self.handles = [
            layer.conv.register_forward_pre_hook(self.watch(i))
            for i, layer in enumerate(model.masked_modules)
            if i in self.inputs
        ]

    def watch(self, i):
        def count(module, args):
            x = args[0].detach()
            h, w = x.shape[-2:]
            if i not in self.stats:
                self.stats[i] = [h * w, 0, 0, 0]
            if i:
                # Count destinations of each event excluding padding at image boundaries.
                z = x.sum((0, 1), dtype=torch.float32)
                z[[0, -1], :] *= 2 / 3
                z[:, [0, -1]] *= 2 / 3
                self.stats[i][1] += z.sum() * 9 * self.outputs[i]
                self.stats[i][2] += x.sum(dtype=torch.float32)
                self.stats[i][3] += ((x != 0) & (x != 1)).sum()

        return count

    def finish(self, n):
        for handle in self.handles:
            handle.remove()
        m = self.model
        weights = {i: int(x.sum()) * self.outputs[i] * 9 for i, x in self.inputs.items()}
        head = m.dim * m.n_classes
        ops = sum(weights[i] * s[0] for i, s in self.stats.items()) + head
        mac = weights[0] * self.stats[0][0] * m.T + head
        ac = float(sum(s[1] for s in self.stats.values())) / n
        bad = int(sum(s[3] for s in self.stats.values()))
        total = sum(s[0] * m.dim * n * m.T for i, s in self.stats.items() if i)
        rates = [
            float(self.stats[i][2]) / (n * m.T * m.dim * self.stats[i][0]) if i in self.stats else None
            for i in range(3, 3 + 2 * m.spec.n, 2)
        ]
        return dict(
            connections=sum(weights.values()) + head,
            neurons=sum(self.outputs[i] for i in self.stats),
            flops=ops,
            adr_mj=ops * 0.9 * m.T / 1e9,
            mac=mac,
            ac=ac,
            event_mj=(mac * 4.6 + ac * 0.9) / 1e9,
            node_fr=rates,
            nonbinary=bad / max(total, 1),
            active_nodes=len(self.stats) // 2 - 1,
        )
