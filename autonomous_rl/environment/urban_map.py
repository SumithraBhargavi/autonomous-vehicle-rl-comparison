from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np


@dataclass(frozen=True)
class RoadSegment:
    road_id: str
    start: str
    end: str
    points: tuple[tuple[float, float], ...]
    width: float = 8.0
    lanes: int = 2
    one_way: bool = False
    speed_limit: float = 10.0
    kind: str = "street"

    @property
    def length(self) -> float:
        return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.points, self.points[1:]))


@dataclass(frozen=True)
class Crosswalk:
    crosswalk_id: str
    center: tuple[float, float]
    angle: float
    width: float = 8.0


@dataclass(frozen=True)
class StaticObstacleSpec:
    obstacle_id: str
    kind: str
    position: tuple[float, float]
    radius: float


@dataclass(frozen=True)
class UrbanMap:
    map_id: str
    title: str
    nodes: dict[str, tuple[float, float]]
    roads: tuple[RoadSegment, ...]
    intersections: tuple[str, ...]
    traffic_lights: tuple[str, ...]
    stop_signs: tuple[str, ...]
    crosswalks: tuple[Crosswalk, ...]
    obstacles: tuple[StaticObstacleSpec, ...]
    destinations: tuple[str, ...]


def _road(road_id, start, end, nodes, *, width=8.0, lanes=2, one_way=False, speed=10.0, kind="street", bend=0.0):
    p0, p2 = np.asarray(nodes[start], dtype=float), np.asarray(nodes[end], dtype=float)
    points = [p0]
    if bend:
        delta = p2 - p0
        normal = np.array([-delta[1], delta[0]], dtype=float)
        normal /= max(np.linalg.norm(normal), 1e-9)
        control = 0.5 * (p0 + p2) + normal * bend
        for t in np.linspace(0.0, 1.0, 9)[1:-1]:
            points.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * control + t**2 * p2)
    points.append(p2)
    frozen = tuple(tuple(float(c) for c in point) for point in points)
    return RoadSegment(road_id, start, end, frozen, width, lanes, one_way, speed, kind)


def _roundabout(nodes, prefix="rb", radius=11.0):
    names, angles = (f"{prefix}_n", f"{prefix}_e", f"{prefix}_s", f"{prefix}_w"), (90, 0, -90, -180)
    for name, angle in zip(names, angles):
        radians = np.deg2rad(angle)
        nodes[name] = (float(radius * np.cos(radians)), float(radius * np.sin(radians)))
    roads = []
    for index, start in enumerate(names):
        end = names[(index + 1) % 4]
        a0, a1 = angles[index], angles[index + 1] if index < 3 else -270
        arc = np.deg2rad(np.linspace(a0, a1, 13))
        points = tuple((float(radius * np.cos(a)), float(radius * np.sin(a))) for a in arc)
        roads.append(RoadSegment(f"{prefix}_{index}", start, end, points, 7.0, 1, True, 5.0, "roundabout"))
    return roads


def _small_city_block() -> UrbanMap:
    nodes = {
        "A": (-48., 36.), "B": (-16., 36.), "C": (16., 36.), "D": (48., 36.),
        "E": (-48., 0.), "F": (-16., 0.), "G": (16., 0.), "H": (48., 0.),
        "I": (-48., -36.), "J": (-16., -36.), "K": (16., -36.), "L": (48., -36.),
    }
    roads = [
        _road("north_w", "A", "B", nodes, width=9, speed=9), _road("north_e", "C", "D", nodes, width=9, speed=9),
        _road("west_mid", "E", "F", nodes, speed=8), _road("east_mid", "G", "H", nodes, speed=8),
        _road("south_w", "I", "J", nodes, width=9, speed=9), _road("south_e", "K", "L", nodes, width=9, speed=9),
        _road("west_n", "A", "E", nodes), _road("west_s", "E", "I", nodes),
        _road("east_n", "D", "H", nodes), _road("east_s", "H", "L", nodes),
        _road("inner_w", "B", "F", nodes, width=7, bend=2), _road("inner_s", "F", "J", nodes, width=7),
        _road("inner_e", "C", "G", nodes, width=7), _road("inner_se", "G", "K", nodes, width=7, bend=-2),
    ]
    roads.extend(_roundabout(nodes, "circle", 11))
    for road_id, outside, ring in (("approach_e", "G", "circle_e"),
                                   ("approach_w", "F", "circle_w")):
        roads.append(_road(road_id, outside, ring, nodes, width=7, speed=6, bend=2))
    return UrbanMap(
        "small_city_block", "Small city block", nodes, tuple(roads),
        ("E", "F", "G", "H", "circle_n", "circle_e", "circle_s", "circle_w"),
        ("E", "F", "G", "H"), ("I", "L"),
        (Crosswalk("cw_w", (-31., 0.), 90), Crosswalk("cw_e", (31., 0.), 90),
         Crosswalk("cw_n", (0., 28.), 0), Crosswalk("cw_s", (0., -28.), 0)),
        (StaticObstacleSpec("parked_w", "parked_car", (-40., 5.), 1.6),
         StaticObstacleSpec("cones_e", "cones", (39., -4.), 1.0),
         StaticObstacleSpec("barrier_s", "barrier", (0., -31.), 1.4)),
        ("A", "D", "I", "L", "circle_n", "circle_s"),
    )


def _complex_intersection() -> UrbanMap:
    names = "abcdefghijklmno"
    coords = [(-60, 36), (-30, 36), (0, 36), (30, 36), (60, 36),
              (-60, 0), (-30, 0), (0, 0), (30, 0), (60, 0),
              (-60, -36), (-30, -36), (0, -36), (30, -36), (60, -36)]
    nodes = dict(zip(names, coords))
    nodes["spur"] = (60., -60.)
    roads = []
    rows = ("abcde", "fghij", "klmno")
    for row_index, row in enumerate(rows):
        for index in range(4):
            a, b = row[index], row[index + 1]
            if (a, b) == ("g", "h"):
                continue
            roads.append(_road(f"grid_h_{row_index}_{index}", a, b, nodes,
                               width=10 if row_index == 1 else 8, speed=11 if row_index == 1 else 8))
    for column, letters in enumerate(("afk", "bgl", "chm", "din", "ejo")):
        roads.extend((_road(f"grid_v_{column}_n", letters[0], letters[1], nodes),
                      _road(f"grid_v_{column}_s", letters[1], letters[2], nodes)))
    roads.append(_road("dead_end_spur", "o", "spur", nodes, width=5, lanes=1, speed=4))
    roads.extend(_roundabout(nodes, "rb", 13))
    roads.extend((_road("rb_connect_n", "c", "rb_n", nodes, width=7, bend=2.5),
                  _road("rb_connect_e", "i", "rb_e", nodes, width=7, bend=2.5),
                  _road("rb_connect_s", "m", "rb_s", nodes, width=7, bend=-2.5),
                  _road("rb_connect_w", "g", "rb_w", nodes, width=7, bend=-2.5)))
    return UrbanMap(
        "complex_intersections", "Complex intersection network", nodes, tuple(roads),
        ("g", "h", "i", "rb_n", "rb_e", "rb_s", "rb_w"), ("g", "h", "i", "c", "m"), ("spur",),
        (Crosswalk("cw_g", (-30., 5.), 90), Crosswalk("cw_i", (30., 5.), 90),
         Crosswalk("cw_n", (5., 36.), 0), Crosswalk("cw_s", (5., -36.), 0)),
        (StaticObstacleSpec("construction", "construction_barrier", (42., 3.), 1.8),
         StaticObstacleSpec("debris", "debris", (-18., -4.), 1.1),
         StaticObstacleSpec("parked_a", "parked_car", (-49., 5.), 1.7)),
        ("a", "e", "k", "spur", "rb_n", "rb_s"),
    )


def _residential() -> UrbanMap:
    nodes = {
        "west_end": (-62., 0.), "r0": (-42., 0.), "r1": (-18., 0.), "r2": (6., 0.),
        "r3": (30., 0.), "east_end": (52., 0.), "north1": (-18., 22.),
        "north2": (6., 22.), "north_end": (6., 44.), "south1": (-18., -22.),
        "south2": (6., -22.), "south_end": (30., -44.), "park": (30., 26.),
    }
    roads = (
        _road("main_w", "west_end", "r0", nodes, width=7, speed=7),
        _road("main_0", "r0", "r1", nodes, width=7, speed=7),
        _road("main_1", "r1", "r2", nodes, width=7, speed=7),
        _road("main_2", "r2", "r3", nodes, width=7, speed=7),
        _road("main_e", "r3", "east_end", nodes, width=7, speed=7),
        _road("north_branch", "r1", "north1", nodes, width=5.5, lanes=1, speed=5),
        _road("north_cross", "north1", "north2", nodes, width=5.5, lanes=1, speed=5),
        _road("north_dead_end", "north2", "north_end", nodes, width=5, lanes=1, speed=4),
        _road("south_branch", "r1", "south1", nodes, width=5.5, lanes=1, speed=5),
        _road("south_cross", "south1", "south2", nodes, width=5.5, lanes=1, speed=5),
        _road("south_dead_end", "south2", "south_end", nodes, width=5, lanes=1, speed=4, bend=-5),
        _road("park_branch", "r3", "park", nodes, width=5, lanes=1, speed=4, bend=5),
    )
    return UrbanMap(
        "residential", "Residential neighborhood", nodes, roads, ("r1", "r3"), ("r1",),
        ("north_end", "south_end", "west_end", "east_end"),
        (Crosswalk("school_crossing", (-6., 0.), 90), Crosswalk("park_crossing", (30., 8.), 0, 5),),
        (StaticObstacleSpec("parked_home", "parked_car", (-33., 2.8), 1.5),
         StaticObstacleSpec("cones_home", "cones", (11., -3.), 0.9),
         StaticObstacleSpec("roadwork", "construction_barrier", (-18., 18.), 1.3)),
        ("west_end", "east_end", "north_end", "south_end", "park"),
    )


def _urban() -> UrbanMap:
    nodes = {
        "west_end": (-62., 0.), "r0": (-42., 0.), "r1": (-18., 0.), "r2": (6., 0.),
        "r3": (30., 0.), "east_end": (52., 0.), "north1": (-18., 22.),
        "north2": (6., 22.), "north_end": (6., 44.), "south1": (-18., -22.),
        "south2": (6., -22.), "south_end": (30., -44.), "park": (30., 26.),
    }
    roads = (
        _road("main_w", "west_end", "r0", nodes, width=7, speed=7),
        _road("main_0", "r0", "r1", nodes, width=7, speed=7),
        _road("main_1", "r1", "r2", nodes, width=7, speed=7),
        _road("main_2", "r2", "r3", nodes, width=7, speed=7),
        _road("main_e", "r3", "east_end", nodes, width=7, speed=7),
        _road("north_branch", "r1", "north1", nodes, width=5.5, lanes=1, speed=5),
        _road("north_cross", "north1", "north2", nodes, width=5.5, lanes=1, speed=5),
        _road("north_dead_end", "north2", "north_end", nodes, width=5, lanes=1, speed=4),
        _road("south_branch", "r1", "south1", nodes, width=5.5, lanes=1, speed=5),
        _road("south_cross", "south1", "south2", nodes, width=5.5, lanes=1, speed=5),
        _road("south_dead_end", "south2", "south_end", nodes, width=5, lanes=1, speed=4, bend=-5),
        _road("park_branch", "r3", "park", nodes, width=5, lanes=1, speed=4, bend=5),
    )
    return UrbanMap(
        "residential", "Residential neighborhood", nodes, roads, ("r1", "r3"), ("r1",),
        ("north_end", "south_end", "west_end", "east_end"),
        (Crosswalk("school_crossing", (-6., 0.), 90), Crosswalk("park_crossing", (30., 8.), 0, 5),),
        (StaticObstacleSpec("parked_home", "parked_car", (-33., 2.8), 1.5),
         StaticObstacleSpec("cones_home", "cones", (11., -3.), 0.9),
         StaticObstacleSpec("roadwork", "construction_barrier", (-18., 18.), 1.3)),
        ("west_end", "east_end", "north_end", "south_end", "park"),
    )


def available_maps() -> dict[str, UrbanMap]:
    return {"small_city_block": _small_city_block(),
            "complex_intersections": _complex_intersection(),
            "residential": _residential(),
            "urban_new":_urban()}


def get_map(map_id: str) -> UrbanMap:
    maps = available_maps()
    if map_id not in maps:
        raise KeyError(f"Unknown urban map {map_id!r}; choose from {', '.join(maps)}")
    return maps[map_id]