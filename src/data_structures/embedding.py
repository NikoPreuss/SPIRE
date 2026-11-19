import heapq
import math
import os
import warnings
from multiprocessing import get_context

import numpy as np

from src.data_structures.graph import Graph

# unused speed slots of a plain embedding are NaN; np.nanmax/np.nanmin warn on all-NaN slices.
warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)

# Set once per worker process by _init_query_worker(), so the phase-2 searches
# can run in a multiprocessing.Pool without pickling the graph for each task.
_worker_graph: Graph | None = None


def _available_workers(n_tasks: int) -> int:
    """Number of workers for n_tasks independent searches.

    Uses the CPUs allocated to this process (SLURM_CPUS_PER_TASK or the CPU
    affinity mask), capped at n_tasks.
    """
    n_cpus = None
    env = os.environ.get("SLURM_CPUS_PER_TASK")
    if env:
        try:
            n_cpus = int(env)
        except ValueError:
            n_cpus = None
    if n_cpus is None:
        try:
            n_cpus = len(os.sched_getaffinity(0))
        except AttributeError:  # not available on Windows/macOS
            n_cpus = os.cpu_count() or 1
    return max(1, min(n_tasks, n_cpus))


class _BackwardSearch:
    """Resumable Dijkstra from `source` over a reversed graph in one cost dimension at one speed index.

    Stores parents and edge costs, so the route from any settled node to `source`
    (in original edge direction) can be reconstructed.
    """
    __slots__ = ("adjacency", "cost_index", "dim", "tentative", "settled", "parent", "parent_costs",
                 "heap", "region_left")

    def __init__(self, adjacency, n_nodes: int, source: int, cost_index: int, dim: int):
        self.adjacency = adjacency
        self.cost_index = cost_index
        self.dim = dim
        self.tentative = [math.inf] * n_nodes
        self.settled = bytearray(n_nodes)
        self.parent = [-1] * n_nodes
        self.parent_costs = [None] * n_nodes
        self.tentative[source] = 0
        self.heap = [(0, source)]
        self.region_left = 0

    def run(self, stop_at: int | None = None, bound: float = math.inf, region: bytearray | None = None) -> None:
        """Settle nodes until `stop_at` is settled, the next distance exceeds `bound`,
        all `region` nodes are settled, or the heap is empty.

        The heap is kept, so the search can be resumed with other stop conditions.
        """
        heap, tentative, settled = self.heap, self.tentative, self.settled
        parent, parent_costs = self.parent, self.parent_costs
        adjacency, ci, dim = self.adjacency, self.cost_index, self.dim
        if region is not None:
            self.region_left = sum(1 for u, s in enumerate(settled) if region[u] and not s)
            if self.region_left == 0:
                return

        while heap:
            d, u = heap[0]
            if d > bound:
                return
            heapq.heappop(heap)
            if settled[u]:
                continue
            settled[u] = 1
            for v, costs in adjacency[u]:
                nd = d + costs[ci][dim]
                if nd < tentative[v]:
                    tentative[v] = nd
                    parent[v] = u
                    parent_costs[v] = costs
                    heapq.heappush(heap, (nd, v))
            if u == stop_at:
                return
            if region is not None and region[u]:
                self.region_left -= 1
                if self.region_left == 0:
                    return

    def distances(self, fill: float) -> np.ndarray:
        """Settled distances; `fill` for every node not settled."""
        dist = np.array(self.tentative, dtype=float)
        dist[np.frombuffer(bytes(self.settled), dtype=np.uint8) == 0] = fill
        return dist

    def route_from(self, node: int) -> list[tuple[int, tuple]]:
        """Route from settled `node` to the source as [(next_node, edge cost vector at this speed), ...]."""
        steps = []
        parent, parent_costs, ci = self.parent, self.parent_costs, self.cost_index
        while parent[node] != -1:
            steps.append((parent[node], parent_costs[node][ci]))
            node = parent[node]
        return steps


_worker_region: bytearray | None = None


def _init_query_worker(graph: Graph, region: bytearray) -> None:
    global _worker_graph, _worker_region
    _worker_graph = graph
    _worker_region = region


def _region_search_task(source: int, start: int, cost_index: int, dim: int, graph=None, region=None):
    """Run one phase-2 search until all region nodes are settled.

    Returns the distances (NaN where not settled) and the route from `start`.
    Uses the worker globals unless graph and region are given.
    """
    graph = _worker_graph if graph is None else graph
    region = _worker_region if region is None else region
    search = _BackwardSearch(graph.adjacency, graph.n_nodes, source, cost_index, dim)
    search.run(region=region)
    return search.distances(np.nan), search.route_from(start)


def create_query_embedding(graph: Graph, target: int, start: int, pref_based: bool = False):
    """Query embedding with the target as the only reference node.

    Phase 1 (cut-off of Shekelyan et al., DASFAA'14, after Machuca & Mandow): the time search at
    the fastest speed and the energy search at the slowest speed run until the start is settled,
    giving SP1 (min time) and SP2 (min energy). Both then continue up to UB_time = time(SP2) and
    UB_energy = energy(SP1). The region R of nodes settled in both searches contains every node of
    every skyline path; nodes outside R get the bound, which is a valid lower bound for them.

    Phase 2 (pref_based only): the remaining 2k-2 per-speed searches, each run until all nodes of
    R are settled. Nodes outside R keep their phase-1 vector for every speed.

    graph must be the reversed graph. Returns the embedding [1, k, n_nodes, 2] (unused speed slots
    NaN in the plain case) and the start-target routes found, as a list of
    (speed index, [(next_node, edge cost vector), ...]), used to seed the target skyline.
    """
    n, k = graph.n_nodes, graph.k
    fast, slow = k - 1, 0

    time_search = _BackwardSearch(graph.adjacency, n, target, fast, 0)
    energy_search = _BackwardSearch(graph.adjacency, n, target, slow, 1)
    time_search.run(stop_at=start)
    energy_search.run(stop_at=start)

    routes = []
    ub_time = ub_energy = math.inf
    if time_search.settled[start] and energy_search.settled[start]:
        time_route = time_search.route_from(start)
        energy_route = energy_search.route_from(start)
        routes = [(fast, time_route), (slow, energy_route)]
        ub_time = sum(c[0] for _, c in energy_route)
        ub_energy = sum(c[1] for _, c in time_route)

    time_search.run(bound=ub_time)
    energy_search.run(bound=ub_energy)

    # unreachable nodes (bound inf when start is unreachable) fall back to the trivial bound 0
    fill_time = ub_time if math.isfinite(ub_time) else 0.0
    fill_energy = ub_energy if math.isfinite(ub_energy) else 0.0
    lb_time = time_search.distances(fill_time)
    lb_energy = energy_search.distances(fill_energy)

    embedding = np.full([1, k, n, 2], np.nan)
    if not pref_based:
        embedding[0, 0, :, 0] = lb_time
        embedding[0, 0, :, 1] = lb_energy
        return embedding, routes

    embedding[0, :, :, 0] = lb_time
    embedding[0, :, :, 1] = lb_energy

    region = bytearray(a & b for a, b in zip(time_search.settled, energy_search.settled))
    region_idx = np.flatnonzero(np.frombuffer(bytes(region), dtype=np.uint8))

    tasks = [(s, 0) for s in range(k) if s != fast] + [(s, 1) for s in range(k) if s != slow]
    if not tasks:
        return embedding, routes

    ctx = None
    try:
        ctx = get_context("fork")
    except ValueError:
        ctx = None  # no fork on this platform (e.g. Windows); run serially

    args = [(target, start, s, dim) for s, dim in tasks]
    if ctx is not None:
        # with fork, graph and region are shared copy-on-write; the searches only read them
        with ctx.Pool(processes=_available_workers(len(tasks)), initializer=_init_query_worker,
                      initargs=(graph, region)) as pool:
            results = pool.starmap(_region_search_task, args)
    else:
        results = [_region_search_task(*a, graph=graph, region=region) for a in args]

    for (s, dim), (dist, route) in zip(tasks, results):
        embedding[0, s, region_idx, dim] = dist[region_idx]
        if routes:
            routes.append((s, route))

    return embedding, routes


def calculate_pref_network_distance_estimations(
    embedding: np.ndarray,
    source_node: int,
    destination_node: int,
) -> np.ndarray:
    """One lower-bound vector per speed level, shape [k, 2].

    lb[i] is the max over reference nodes at speed level i; lb[0] is the
    energy-efficient (slowest) and lb[k-1] the time-efficient (fastest) bound.
    """
    src_to_refs = embedding[:, :, source_node, :]      # [n_refs, k, 2]
    dst_to_refs = embedding[:, :, destination_node, :]  # [n_refs, k, 2]
    with np.errstate(all="ignore"):
        lb = np.nanmax(src_to_refs - dst_to_refs, axis=0)   # [k, 2]
    np.nan_to_num(lb, nan=0.0, copy=False)
    np.clip(lb, 0, None, out=lb)
    return lb


# estimate the network distance (using Kriegel et al.'s estimation).
def calculate_network_distance_estimations(
    embedding: np.ndarray,
    source_node: int,
    destination_node: int
) -> np.ndarray:

    src_to_refs = embedding[:, :, source_node, :]
    dst_to_refs = embedding[:, :, destination_node, :]

    # max over ref nodes per speed, then min over speeds: a path may mix speeds,
    # so only the per-dimension minimum is a valid lower bound. In a plain
    # embedding only speed index 0 is filled (others NaN).
    with np.errstate(all="ignore"):
        network_distance_estimations = np.nanmin(np.nanmax(src_to_refs - dst_to_refs, axis=0), axis=0)

    # NaN (unreachable from the reference) falls back to the trivial lower bound 0
    np.nan_to_num(network_distance_estimations, nan=0.0, copy=False)
    network_distance_estimations.clip(min=0, out=network_distance_estimations)

    return network_distance_estimations
