"""Random directed acyclic graphs for the backbone.

The topology follows CogniSNN (Huang et al., 2025): sample an *undirected* random graph
(Erdos-Renyi, Watts-Strogatz or Barabasi-Albert), then orient every edge from the
lower-numbered node to the higher-numbered one, which makes it a DAG.

CogniSNN numbers the blocks of the network as follows (see ``get_graph_info`` and
``RandWire`` in its ``graph.py`` / ``smodel.py``):

* block 0 is an extra *input node*: it reads the stem;
* block ``g + 1`` is graph node ``g``; it reads its lower-numbered neighbours, or the
  input node when it has none (that is what the entry ``0`` means in CogniSNN);
* the readout collects the sink nodes (nodes without an outgoing edge).

``DagSpec`` keeps this numbering: graph node ``g`` lives in block ``g + 1``.

The generators are written here instead of calling networkx so that the same seed gives
the same graph on every machine and every library version.
"""
import random


class DagSpec(object):
    """Immutable description of the graph: predecessors, successors and sinks per node."""

    def __init__(self, n, edges, preds, succs, sinks, mode):
        self.n = n
        self.edges = list(edges)          # (i, j) with i < j
        self.preds = preds                # preds[g]: lower-numbered neighbours of graph node g (may be empty)
        self.succs = succs                # succs[g]: higher-numbered neighbours of graph node g
        self.sinks = sinks                # graph nodes without an outgoing edge
        self.mode = mode

    @property
    def n_blocks(self):
        """Nodes of the backbone: the input node plus one per graph node."""
        return self.n + 1

    def inputs(self, node):
        """Blocks that feed a graph node: its lower neighbours, or the input node if it has none."""
        return [p + 1 for p in self.preds[node]] or [0]

    def gated_nodes(self):
        """Graph nodes whose in-edges can be selected (they have at least one lower neighbour)."""
        return [node for node in range(self.n) if self.preds[node]]

    def edge_groups(self):
        """Sizes of the gated edge groups: the in-edges of every gated node, then the readout edges."""
        return [len(self.preds[node]) for node in self.gated_nodes()] + [len(self.sinks)]

    def path_stats(self):
        """Number of input-to-output paths, their average length and the longest one (in blocks)."""
        count = [0] * self.n_blocks
        length_sum = [0] * self.n_blocks
        longest = [1] * self.n_blocks
        count[0], length_sum[0] = 1, 1                     # the input node
        for node in range(self.n):
            inputs = self.inputs(node)
            block = node + 1
            count[block] = sum(count[b] for b in inputs)
            length_sum[block] = sum(length_sum[b] + count[b] for b in inputs)
            longest[block] = 1 + max(longest[b] for b in inputs)
        paths = sum(count[s + 1] for s in self.sinks)
        return {
            "paths": paths,
            "avg_path_length": (sum(length_sum[s + 1] for s in self.sinks) / paths) if paths else 0.0,
            "longest_path": max(longest[s + 1] for s in self.sinks),
        }


def _er_edges(n, p, rng):
    return [(i, j) for j in range(n) for i in range(j) if rng.random() < p]


def _ws_edges(n, k, p, rng):
    """Watts-Strogatz: a ring where each node is linked to its k nearest neighbours, then rewired."""
    if k <= 0 or k % 2:
        raise ValueError("Watts-Strogatz needs an even k > 0, got k=%s" % k)
    edges = set()
    for node in range(n):
        for step in range(1, k // 2 + 1):
            other = (node + step) % n
            edges.add((min(node, other), max(node, other)))
    for edge in sorted(edges):
        if rng.random() >= p:
            continue
        node = edge[0]
        candidates = [v for v in range(n) if v != node and (min(node, v), max(node, v)) not in edges]
        if candidates:
            edges.discard(edge)
            other = rng.choice(candidates)
            edges.add((min(node, other), max(node, other)))
    return sorted(edges)


def _ba_edges(n, m, rng):
    """Barabasi-Albert preferential attachment: each new node links to m existing nodes."""
    if m <= 0:
        raise ValueError("Barabasi-Albert needs m > 0, got m=%s" % m)
    edges = set((i, j) for j in range(min(m, n)) for i in range(j))
    stubs = [v for edge in edges for v in edge] or list(range(min(m, n)))
    for new in range(min(m, n), n):
        chosen = set()
        target = min(m, new)
        while len(chosen) < target:
            picked = stubs[rng.randrange(len(stubs))]
            if picked != new:
                chosen.add(picked)
        for old in chosen:
            edges.add((old, new))
            stubs.extend([old, new])
    return sorted(edges)


def make_dag(n_nodes, mode="er", p=0.75, k=4, m=3, seed=0):
    """Sample the random DAG with ``n_nodes`` graph nodes.  mode: er | ws | ba | chain | dense."""
    if n_nodes < 2:
        raise ValueError("the graph needs at least 2 nodes")
    rng = random.Random(seed)
    if mode == "er":
        edges = _er_edges(n_nodes, p, rng)
    elif mode == "ws":
        edges = _ws_edges(n_nodes, k, p, rng)
    elif mode == "ba":
        edges = _ba_edges(n_nodes, m, rng)
    elif mode == "chain":
        edges = [(i, i + 1) for i in range(n_nodes - 1)]
    elif mode == "dense":
        edges = [(i, j) for j in range(n_nodes) for i in range(j)]
    else:
        raise ValueError("unknown graph mode: %s" % mode)

    neighbours = [[] for _ in range(n_nodes)]
    for i, j in edges:
        neighbours[i].append(j)
        neighbours[j].append(i)
    preds, succs, sinks = [], [], []
    for node in range(n_nodes):
        preds.append([u for u in neighbours[node] if u < node])
        succs.append([u for u in neighbours[node] if u > node])
        if not succs[node]:
            sinks.append(node)
    return DagSpec(n_nodes, edges, preds, succs, sinks, mode)
