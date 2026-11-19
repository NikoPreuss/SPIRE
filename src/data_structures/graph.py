import numpy as np

CostVector = tuple[float, float]
# adjacency[u] = [(v, [cost_vector,...]), ...]
AdjacencyList = list[list[tuple[int, tuple[CostVector, ...]]]]


class Graph:
    """Directed graph with adjacency lists over nodes identified by external (e.g., H3 cell) IDs.

    Attributes:
        adjacency: per node, a list of (target_index, cost vectors) tuples
        h3_to_idx: external node ID -> internal index
        idx_to_h3: internal index -> external node ID
        n_nodes: number of nodes
        k: number of cost vectors (trade-offs) per edge
    """

    __slots__ = ("adjacency", "h3_to_idx", "idx_to_h3", "n_nodes", "k", "cost_decimals", "_rev")

    def __init__(self, edges: list[tuple[int, int, CostVector]]):
        """Build the graph from (u_id, v_id, costs) edges, assigning internal node indices in order of appearance."""
        self.h3_to_idx: dict[int, int] = {}
        self.idx_to_h3: list[int] = []
        self.adjacency: AdjacencyList = []

        def get_idx(node_id: int) -> int:
            """Return the internal index of node_id, adding the node if it is new."""
            if node_id not in self.h3_to_idx:
                self.h3_to_idx[node_id] = len(self.idx_to_h3)
                self.idx_to_h3.append(node_id)
                self.adjacency.append([])
            return self.h3_to_idx[node_id]

        for u_id, v_id, cost in edges:
            u = get_idx(u_id)
            v = get_idx(v_id)
            self.adjacency[u].append((v, cost))

        self.n_nodes = len(self.adjacency)
        self.k = 0
        self.cost_decimals: int | None = None  # set by domain; None means no rounding
        self._rev: "Graph | None" = None

    def reversed(self) -> "Graph":
        """Return the graph with all edges reversed (computed once and cached).

        Node indices and ID mappings are shared with the original.
        """
        if getattr(self, "_rev", None) is not None:
            return self._rev
        rev_adj: AdjacencyList = [[] for _ in range(self.n_nodes)]
        for u, neighbors in enumerate(self.adjacency):
            for v, cost in neighbors:
                rev_adj[v].append((u, cost))
        rev = object.__new__(Graph)
        rev.adjacency = rev_adj
        rev.h3_to_idx = self.h3_to_idx
        rev.idx_to_h3 = self.idx_to_h3
        rev.n_nodes = self.n_nodes
        rev.k = self.k
        rev.cost_decimals = self.cost_decimals
        rev._rev = self
        self._rev = rev
        return rev
