from typing import List

import h3
import numpy as np
from h3 import polygon_to_cells, cell_to_latlng, grid_ring
import math
from src.data_structures.graph import Graph
from src.domains.ocean.shipPower import edge_costs


def get_ocean_data_at(ocean_data, coords_lat_lon):
    # Retrieve ocean data (e.g., surface currents) at the closest grid point to the specified latitude and longitude.
    lat, lon = coords_lat_lon
    return ocean_data.sel(
        longitude=lon,
        latitude=lat,
        method="nearest"
    )


def generate_ocean_graph(ocean_data, h3_resolution: int, poly_map: h3.LatLngPoly) -> Graph:
    """
    Generates a graph representation of navigable ocean areas within a given polygon.
    Nodes correspond to H3 cells inside the polygon that contain water data.
    Edges are created between adjacent water cells with default infinite costs.

    Parameters:
        ocean_data: dataset with ocean environment data
        h3_resolution: integer specifying the H3 resolution
        poly_map: GeoJSON polygon defining the area of interest

    Returns:
        Graph object representing water nodes and adjacency edges
    """
    def is_water(h3_index):
        # if there is no data for surface current, we assume there is no navigable water
        lat_lon = cell_to_latlng(h3_index)
        node_ocean_data = get_ocean_data_at(ocean_data, lat_lon)
        return not math.isnan(node_ocean_data['uo'])  # If data exists, it's water

    # Convert polygon into a list of H3 indices at the specified resolution
    map_h3_indices = list(polygon_to_cells(poly_map, h3_resolution))

    # Filter H3 indices to only those that contain water
    water_cells = {
        h3_idx for h3_idx in map_h3_indices
        if is_water(h3_idx)
    }

    # Create adjacency edges between each water node and its immediate neighbors
    edges = []
    for source_h3 in water_cells:
        # grid_ring(source_index, 1) returns neighbors exactly 1 step away
        for neighbor_h3 in grid_ring(source_h3, 1):
            if neighbor_h3 in water_cells:
                # Initialize edge cost as (inf, inf) placeholder
                edges.append((source_h3, neighbor_h3, (math.inf, math.inf)))

    return Graph(edges)


def generate_edge_costs_inplace(ocean_graph: Graph, ocean_data, speeds: List[float]):
    """
    Compute and update the cost of traveling along each edge in the ocean graph,
    taking into account vessel speeds and oceanographic conditions at the edge center.

    This function modifies the graph in-place.

    Parameters:
        ocean_graph: Graph object whose adjacency list will be updated
        ocean_data: dataset containing oceanographic conditions
        speeds: list of vessel speeds for which costs are computed

    Returns:
        The same Graph object with updated edge costs
    """

    ocean_graph.k = len(speeds)
    speeds = arr = np.array(speeds)

    # Iterate over all source nodes in the adjacency list
    for source_idx, targets in enumerate(ocean_graph.adjacency):
        source_h3 = ocean_graph.idx_to_h3[source_idx]  # Convert node index to H3
        source_lat, source_lon = cell_to_latlng(source_h3)          # Convert H3 to (lat, lon)

        new_adjacency = []
        for (target_idx, _) in targets:
            target_h3 = ocean_graph.idx_to_h3[target_idx]
            target_lat, target_lon = cell_to_latlng(target_h3)

            edge_lat_lon = (
                (source_lat + target_lat) / 2.0,
                (source_lon + target_lon) / 2.0
            )

            # Retrieve oceanographic conditions at the edge midpoint
            edge_center_ocean_data = get_ocean_data_at(ocean_data, edge_lat_lon)

            # if there is no data for surface current, we assume there is no navigable water
            if math.isnan(edge_center_ocean_data['uo']):
                continue

            # Compute travel costs using vessel speeds and ocean conditions
            raw_costs = edge_costs(
                (source_lat, source_lon),
                (target_lat, target_lon),
                speeds,
                edge_center_ocean_data
            )
            # Round to integers. The smallest gap between two speed levels of an
            # edge is far above 1 (>= 227 for time, >= 5.4 for energy at k=20),
            # so rounding never merges or reorders distinct trade-offs. Integer
            # costs also make path-cost sums exact (Graph.cost_decimals = None).
            costs = tuple(
                (round(t), round(f))
                for t, f in raw_costs
            )

            # Update the adjacency list with the calculated costs
            new_adjacency.append((target_idx, costs))
        ocean_graph.adjacency[source_idx] = new_adjacency

    ocean_graph.cost_decimals = None
    return ocean_graph
