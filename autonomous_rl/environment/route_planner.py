from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from autonomous_rl.environment.urban_map import RoadSegment, UrbanMap


@dataclass(frozen=True)
class PlannedRoute:
    nodes: tuple[str, ...]
    roads: tuple[RoadSegment, ...]
    points: np.ndarray
    length: float


def neighbors(urban_map: UrbanMap, node: str):
    for road in urban_map.roads:
        if road.start == node:
            yield road.end, road, False
        if road.end == node and not road.one_way:
            yield road.start, road, True


def shortest_route(urban_map: UrbanMap, start: str, goal: str) -> PlannedRoute:
    if start not in urban_map.nodes or goal not in urban_map.nodes:
        raise KeyError(f"Unknown route endpoint: {start!r} -> {goal!r}")
    distances = {start: 0.0}
    previous: dict[str, tuple[str, RoadSegment, bool]] = {}
    queue = [(0.0, start)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance != distances.get(node):
            continue
        if node == goal:
            break
        for next_node, road, reversed_edge in neighbors(urban_map, node):
            next_distance = distance + road.length
            if next_distance < distances.get(next_node, float("inf")):
                distances[next_node] = next_distance
                previous[next_node] = (node, road, reversed_edge)
                heapq.heappush(queue, (next_distance, next_node))
    if goal not in distances:
        raise ValueError(f"No directed route exists from {start!r} to {goal!r} on {urban_map.map_id}")

    path_nodes = [goal]
    path_edges: list[tuple[RoadSegment, bool]] = []
    cursor = goal
    while cursor != start:
        prior, road, reversed_edge = previous[cursor]
        path_nodes.append(prior)
        path_edges.append((road, reversed_edge))
        cursor = prior
    path_nodes.reverse()
    path_edges.reverse()

    route_points: list[tuple[float, float]] = []
    roads: list[RoadSegment] = []
    for road, reversed_edge in path_edges:
        points = road.points[::-1] if reversed_edge else road.points
        route_points.extend(points if not route_points else points[1:])
        roads.append(road)
    points_array = np.asarray(route_points, dtype=np.float64)
    length = float(np.linalg.norm(np.diff(points_array, axis=0), axis=1).sum()) if len(points_array) > 1 else 0.0
    return PlannedRoute(tuple(path_nodes), tuple(roads), points_array, length)


def reachable_nodes(urban_map: UrbanMap, start: str) -> set[str]:
    reached = {start}
    pending = [start]
    while pending:
        node = pending.pop()
        for next_node, _, _ in neighbors(urban_map, node):
            if next_node not in reached:
                reached.add(next_node)
                pending.append(next_node)
    return reached