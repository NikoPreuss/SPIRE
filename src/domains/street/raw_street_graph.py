from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RawStreetGraph:
    """Street graph topology without edge costs: the physical edge properties
    needed to compute the costs for any k."""
    # (u_idx, v_idx, length_m, max_speed_ms)
    edges: list[tuple[int, int, float, float]]
    n_nodes: int
