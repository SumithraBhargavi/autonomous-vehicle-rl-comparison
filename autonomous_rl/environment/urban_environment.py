from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from autonomous_rl.config import LidarConfig, ROAD_CONDITIONS, TrainingConfig, VehicleConfig
from autonomous_rl.environment.driving_env import DQNDrivingEnv
from autonomous_rl.environment.lidar import LidarSensor
from autonomous_rl.environment.sensor_degradation import apply_sensor_degradation
from autonomous_rl.environment.urban_entities import Pedestrian, StaticObstacle, TrafficLight
from autonomous_rl.environment.urban_map import UrbanMap, available_maps, get_map
from autonomous_rl.environment.vehicle import Vehicle
from autonomous_rl.environment.route_planner import PlannedRoute, shortest_route

URBAN_OBSERVATION_VERSION = "urban_v3"
URBAN_ACTION_CONTRACT_VERSION = "urban_actions_v3"
URBAN_CONTINUOUS_ACTION_CONTRACT = "continuous_steer_signed_longitudinal_v3"
URBAN_DQN_ACTION_CONTRACT = "urban_dqn_v3"
URBAN_STATE_FEATURES = (
    "speed", "steering", "signed_route_cte", "route_heading_error", "route_progress",
    "destination_distance", "destination_bearing", "next_maneuver_angle",
    "next_maneuver_distance", "signal_red", "signal_yellow", "signal_green",
    "signal_none", "signal_distance", "pedestrian_distance", "pedestrian_longitudinal",
    "pedestrian_lateral", "pedestrian_present",
)
URBAN_DQN_LONGITUDINAL_COMMANDS = (0.0, 0.1, 0.2, 0.45, 0.7, 1.0)
URBAN_DQN_ACTIONS = tuple(
    (float(steering), command)
    for steering in np.linspace(-1.0, 1.0, 7)
    for command in URBAN_DQN_LONGITUDINAL_COMMANDS
)


class UrbanRoadNetwork:
    def __init__(self, urban_map: UrbanMap):
        self.urban_map = urban_map
        sample_points = []
        sample_widths = []
        segment_starts, segment_vectors, segment_widths, segment_owners = [], [], [], []
        for road_index, road in enumerate(urban_map.roads):
            points = np.asarray(road.points, dtype=float)
            for start, end in zip(points, points[1:]):
                segment_starts.append(start)
                segment_vectors.append(end - start)
                segment_widths.append(road.width)
                segment_owners.append(road_index)
                distance = float(np.linalg.norm(end - start))
                count = max(1, int(math.ceil(distance / 1.0)))
                for fraction in np.linspace(0.0, 1.0, count, endpoint=False):
                    sample_points.append(start + (end - start) * fraction)
                    sample_widths.append(road.width)
                sample_points.append(end)
                sample_widths.append(road.width)
        self._samples = np.asarray(sample_points, dtype=float)
        self._widths = np.asarray(sample_widths, dtype=float)
        self._segment_starts = np.asarray(segment_starts, dtype=float)
        self._segment_vectors = np.asarray(segment_vectors, dtype=float)
        self._segment_squared_lengths = np.einsum("ij,ij->i", self._segment_vectors, self._segment_vectors)
        self._segment_lengths = np.sqrt(self._segment_squared_lengths)
        self._segment_widths = np.asarray(segment_widths, dtype=float)
        self._segment_owners = np.asarray(segment_owners, dtype=int)
        try:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self._samples)
        except ImportError:
            self._tree = None

    def nearest_road(self, position: np.ndarray) -> tuple[float, RoadSegment, np.ndarray, np.ndarray]:
        point = np.asarray(position, dtype=float)
        fractions = np.clip(np.einsum("ij,ij->i", point - self._segment_starts, self._segment_vectors)
                            / np.maximum(self._segment_squared_lengths, 1e-9), 0.0, 1.0)
        projected = self._segment_starts + fractions[:, None] * self._segment_vectors
        distances = np.linalg.norm(point - projected, axis=1)
        index = int(np.argmin(distances))
        tangent = self._segment_vectors[index] / max(float(self._segment_lengths[index]), 1e-9)
        road = self.urban_map.roads[int(self._segment_owners[index])]
        return float(distances[index]), road, projected[index], tangent

    def is_off_track(self, position: np.ndarray) -> bool:
        return self.edge_clearance(position) > 0.0

    def edge_clearance(self, position: np.ndarray) -> float:
        """Signed distance to the union of road corridors (negative is on-road)."""
        point = np.asarray(position, dtype=float)
        dx = point[0] - self._segment_starts[:, 0]
        dy = point[1] - self._segment_starts[:, 1]
        dot = dx * self._segment_vectors[:, 0] + dy * self._segment_vectors[:, 1]
        frac = np.clip(dot / self._segment_squared_lengths, 0.0, 1.0)
        p_dx = dx - frac * self._segment_vectors[:, 0]
        p_dy = dy - frac * self._segment_vectors[:, 1]
        dist = np.sqrt(p_dx * p_dx + p_dy * p_dy)
        return float(np.min(dist - self._segment_widths / 2.0))


class UrbanTrafficVehicle:
    def __init__(self, vehicle_id: int, vehicle: Vehicle, route: PlannedRoute, target_speed: float):
        self.vehicle_id = vehicle_id
        self.vehicle = vehicle
        self.route = route
        self.target_speed = target_speed
        self.waypoint_index = min(1, len(route.points) - 1)
        self.safety_events = 0


class UrbanDrivingEnv(gym.Env):
    """Urban task with new signed inputs; optional adapter preserves legacy policy bounds/actions."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        map_id: str = "small_city_block",
        algorithm: str = "dqn",
        seed: int = 0,
        num_vehicles: int = 5,
        num_pedestrians: int = 4,
        num_obstacles: int | None = None,
        traffic_density: str = "medium",
        gaussian_noise: float = 0.0,
        beam_dropout: float = 0.0,
        sector_dropout: float = 0.0,
        road_condition: str = "NORMAL",
        legacy_policy_compatibility: bool = False,
    ):
        super().__init__()
        if num_vehicles not in (1, 3, 5, 10):
            raise ValueError("num_vehicles must be one of 1, 3, 5, or 10")
        if num_pedestrians < 0:
            raise ValueError("num_pedestrians cannot be negative")
        if num_obstacles is not None and num_obstacles < 0:
            raise ValueError("num_obstacles cannot be negative")
        if traffic_density not in ("low", "medium", "high"):
            raise ValueError("traffic_density must be low, medium, or high")
        self.map_id = map_id
        self.urban_map = get_map(map_id)
        self.algorithm = algorithm.lower()
        self.legacy_policy_compatibility = bool(legacy_policy_compatibility)
        self.num_vehicles = num_vehicles
        self.num_pedestrians = num_pedestrians
        self.traffic_density = traffic_density
        self.gaussian_noise = float(np.clip(gaussian_noise, 0.0, 0.5))
        self.beam_dropout = float(np.clip(beam_dropout, 0.0, 0.5))
        self.sector_dropout = float(np.clip(sector_dropout, 0.0, 0.5))
        if road_condition not in ROAD_CONDITIONS:
            raise ValueError(f"Unknown road condition: {road_condition}")
        self.road_condition = road_condition
        self.seed_value = seed
        self.config = TrainingConfig()
        self.config.lidar = LidarConfig()
        self.config.vehicle = VehicleConfig()
        self.config.vehicle.friction = ROAD_CONDITIONS[road_condition]
        self.config.vehicle.road_condition = road_condition
        self.road_network = UrbanRoadNetwork(self.urban_map)
        self.lidar = LidarSensor(self.config.lidar, self.road_network)
        # Long enough to wait through signal phases even in denser demo traffic.
        self.max_steps = 1200
        dqn_actions = DQNDrivingEnv.DISCRETE_ACTIONS if self.legacy_policy_compatibility else URBAN_DQN_ACTIONS
        if self.algorithm == "dqn":
            self.action_space = spaces.Discrete(len(dqn_actions))
        elif self.legacy_policy_compatibility:
            # Preserve the legacy benchmark adapter's original asymmetric bounds.
            self.action_space = spaces.Box(
                low=np.array([-1.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32), dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        # Preserve the checkpoint input width, but give signed route/steering
        # errors signed bounds so new urban policies can distinguish left/right.
        if self.legacy_policy_compatibility:
            self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(37,), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(
                low=np.asarray([0.0] * 33 + [-1.0, -1.0, -1.0, 0.0]
                               + [0.0, -1.0, -1.0, 0.0]
                               + [0.0, 0.0, 0.0, 0.0]
                               + [0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
                high=np.ones(50, dtype=np.float32), dtype=np.float32,
            )
        self.num_obstacles = len(self.urban_map.obstacles) if num_obstacles is None else num_obstacles
        self.static_obstacles = []
        self.traffic_lights = {
            node: TrafficLight(node, *self.urban_map.nodes[node]) for node in self.urban_map.traffic_lights
        }
        self.ego_vehicle = Vehicle(self.config.vehicle)
        self.ego_route: PlannedRoute | None = None
        self.ego_start = ""
        self.ego_goal = ""
        self.traffic_vehicles: list[UrbanTrafficVehicle] = []
        self.pedestrians: list[Pedestrian] = []
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_done = False
        self.collision_count = 0
        self.pedestrian_safety_events = 0
        self.traffic_light_violation_count = 0
        self._violated_signal_ids: set[str] = set()
        self.safety_override_counts = {
            "obstacle_steering": 0, "obstacle_braking": 0, "traffic_signal_braking": 0,
        }
        self.last_safety_overrides: tuple[str, ...] = ()
        self.offroad = False
        self.last_lidar_raw = np.ones(32, dtype=np.float32)
        self.last_lidar_detections: list[dict[str, Any]] = []
        self.show_lidar = True
        self.ego_waypoint_index = 1
        self._stationary_steps = 0
        self.current_info: dict[str, Any] = {}
        self.last_avoiding: str | None = None
        self._active_avoidance: tuple[str, int | str, float] | None = None
        self.fault_schedule: dict[str, Any] | None = None
        self.fault_step = 0
        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    @property
    def vehicle(self):
        return self.ego_vehicle

    @property
    def traffic(self):
        return self.traffic_vehicles

    def _make_route(self, start: str, goal: str) -> PlannedRoute:
        return shortest_route(self.urban_map, start, goal)

    def _route_position(
        self, route: PlannedRoute, position: np.ndarray, progress_hint: float | None = None
    ) -> tuple[float, float, np.ndarray]:
        points = np.asarray(route.points, dtype=float)
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        fractions = np.clip(np.einsum("ij,ij->i", np.asarray(position) - points[:-1], segments)
                            / np.maximum(lengths ** 2, 1e-9), 0.0, 1.0)
        projected = points[:-1] + fractions[:, None] * segments
        distances = np.linalg.norm(np.asarray(position) - projected, axis=1)
        candidate_progress = np.concatenate(([0.0], np.cumsum(lengths[:-1]))) + fractions * lengths
        hint_distance = None if progress_hint is None else float(np.clip(progress_hint, 0.0, 1.0)) * route.length
        minimum_progress = max(0.0, hint_distance - 4.0) if hint_distance is not None else 0.0
        maximum_progress = min(route.length, hint_distance + 12.0) if hint_distance is not None else route.length
        mask = (candidate_progress >= minimum_progress - 1e-6) & (candidate_progress <= maximum_progress + 1e-6)
        if not np.any(mask):
            mask = np.ones(len(lengths), dtype=bool)
        indices = np.flatnonzero(mask)
        best_index = int(indices[np.argmin(distances[indices])])
        heading = segments[best_index] / max(float(lengths[best_index]), 1e-9)
        return float(distances[best_index]), float(candidate_progress[best_index] / max(route.length, 1e-9)), heading

    def _make_npc(self, vehicle_id: int, start: str, goal: str) -> UrbanTrafficVehicle:
        route = self._make_route(start, goal)
        start_point = route.points[0]
        direction = route.points[1] - route.points[0]
        heading = math.atan2(direction[1], direction[0])
        vehicle = Vehicle(VehicleConfig())
        vehicle.config.friction = ROAD_CONDITIONS[self.road_condition]
        vehicle.config.road_condition = self.road_condition
        vehicle.reset(float(start_point[0]), float(start_point[1]), heading, velocity=1.5)
        speed_base = {"low": 4.0, "medium": 6.0, "high": 8.0}[self.traffic_density]
        target_speed = float(np.clip(self._rng.normal(speed_base, 0.7), 2.5, 9.0))
        return UrbanTrafficVehicle(vehicle_id, vehicle, route, target_speed)

    def _spawn_traffic(self) -> None:
        self.traffic_vehicles = []
        count = self.num_vehicles - 1
        ego_position = np.array([self.ego_vehicle.x, self.ego_vehicle.y])
        starts = [
            node for node, position in self.urban_map.nodes.items()
            if node != self.ego_start and np.linalg.norm(np.asarray(position) - ego_position) > 8.0
        ]
        if not starts:
            return
        starts = [starts[index] for index in self._rng.permutation(len(starts))]
        for vehicle_id in range(count):
            start = starts[vehicle_id % len(starts)]
            options = [node for node in self.urban_map.nodes if node != start]
            goal = options[int(self._rng.integers(0, len(options)))]
            self.traffic_vehicles.append(self._make_npc(vehicle_id, start, goal))

    def _spawn_pedestrians(self) -> None:
        self.pedestrians = []
        if not self.urban_map.crosswalks:
            return
        for pedestrian_id in range(self.num_pedestrians):
            crosswalk = self.urban_map.crosswalks[pedestrian_id % len(self.urban_map.crosswalks)]
            self.pedestrians.append(Pedestrian.at_crosswalk(pedestrian_id, crosswalk, self._rng))

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        if "map_id" in options and options["map_id"] != self.map_id:
            self.set_map(str(options["map_id"]))
        self.static_obstacles = [
            StaticObstacle.from_spec(spec)
            for spec in self.urban_map.obstacles[:self.num_obstacles]
        ]
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_done = False
        self.last_avoiding = None
        self._active_avoidance = None
        self.offroad = False
        self.fault_step = 0
        self._rng = np.random.default_rng(self.seed_value if seed is None else seed)
        self.traffic_lights = {
            node: TrafficLight(node, *self.urban_map.nodes[node]) for node in self.urban_map.traffic_lights
        }
        requested_start = options.get("start_node")
        requested_goal = options.get("goal_node")
        if requested_start is not None or requested_goal is not None:
            if requested_start not in self.urban_map.destinations or requested_goal not in self.urban_map.destinations:
                raise ValueError("start_node and goal_node must both be valid map destinations")
            if requested_start == requested_goal:
                raise ValueError("start_node and goal_node must be different")
            self.ego_start, self.ego_goal = requested_start, requested_goal
        else:
            start_index = int(self._rng.integers(0, len(self.urban_map.destinations)))
            self.ego_start = self.urban_map.destinations[start_index]
            possible_goals = [node for node in self.urban_map.destinations if node != self.ego_start]
            self.ego_goal = possible_goals[int(self._rng.integers(0, len(possible_goals)))]
        self.ego_route = self._make_route(self.ego_start, self.ego_goal)
        self._cache_ego_route_geometry()
        self.ego_waypoint_index = min(1, len(self.ego_route.points) - 1)
        self._previous_route_progress = 0.0
        self._stationary_steps = 0
        start_point = self.ego_route.points[0]
        heading_vector = self.ego_route.points[1] - self.ego_route.points[0]
        heading = math.atan2(heading_vector[1], heading_vector[0])
        self.ego_vehicle.reset(float(start_point[0]), float(start_point[1]), heading, velocity=2.5)
        self.collision_count = 0
        self.pedestrian_safety_events = 0
        self.traffic_light_violation_count = 0
        self._violated_signal_ids = set()
        self.safety_override_counts = {
            "obstacle_steering": 0, "obstacle_braking": 0, "traffic_signal_braking": 0,
        }
        self.last_safety_overrides = ()
        self.last_policy_action = ()
        self.last_raw_policy_action = ()
        self.last_applied_controls = (0.0, 0.0, 0.0)
        self._spawn_traffic()
        self._spawn_pedestrians()
        observation = self._get_observation()
        info = {
            "map_id": self.map_id,
            "route": self.ego_route.nodes,
            "destination": self.ego_goal,
            "collision": False,
            "collision_count": self.collision_count,
            "pedestrian_collision": False,
            "pedestrian_safety_events": self.pedestrian_safety_events,
            "offroad": False,
        }
        self.current_info = info
        return observation, info

    def set_map(self, map_id: str) -> None:
        self.map_id = map_id
        self.urban_map = get_map(map_id)
        self.road_network = UrbanRoadNetwork(self.urban_map)
        self.lidar = LidarSensor(self.config.lidar, self.road_network)
        self.static_obstacles = [StaticObstacle.from_spec(spec) for spec in self.urban_map.obstacles[:self.num_obstacles]]

    def set_traffic_density(self, density: str) -> None:
        if density not in ("low", "medium", "high"):
            raise ValueError("traffic_density must be low, medium, or high")
        self.traffic_density = density

    def set_sensor_degradation(self, gaussian_noise: float, beam_dropout: float, sector_dropout: float = 0.0) -> None:
        self.gaussian_noise = float(np.clip(gaussian_noise, 0.0, 0.5))
        self.beam_dropout = float(np.clip(beam_dropout, 0.0, 0.5))
        self.sector_dropout = float(np.clip(sector_dropout, 0.0, 0.5))

    def set_fault_schedule(self, schedule: dict[str, Any] | None) -> None:
        self.fault_schedule = schedule
        self.fault_step = 0

    def set_road_condition(self, road_condition: str) -> None:
        if road_condition not in ROAD_CONDITIONS:
            raise ValueError(f"Unknown road condition: {road_condition}")
        self.road_condition = road_condition
        self.config.vehicle.friction = ROAD_CONDITIONS[road_condition]
        self.config.vehicle.road_condition = road_condition
        for npc in self.traffic_vehicles:
            npc.vehicle.config.friction = ROAD_CONDITIONS[road_condition]
            npc.vehicle.config.road_condition = road_condition

    def _all_obstacles(self) -> list[tuple[float, float, float, str, int | str]]:
        obstacles = [(item.x, item.y, item.radius, item.kind, item.obstacle_id) for item in self.static_obstacles]
        obstacles.extend((npc.vehicle.x, npc.vehicle.y, 1.25, "vehicle", npc.vehicle_id) for npc in self.traffic_vehicles)
        obstacles.extend((float(ped.position[0]), float(ped.position[1]), ped.radius, "pedestrian", ped.pedestrian_id) for ped in self.pedestrians)
        return obstacles

    def _lidar_detection_records(self, origin: np.ndarray, heading: float, readings: np.ndarray, obstacle_records):
        records = []
        angles = np.linspace(-self.config.lidar.field_of_view / 2.0, self.config.lidar.field_of_view / 2.0, len(readings))
        for beam_index, (reading, angle) in enumerate(zip(readings, angles)):
            ray_angle = heading + angle
            direction = np.array([math.cos(ray_angle), math.sin(ray_angle)])
            measured_distance = float(reading) * self.config.lidar.max_range
            hit_kind = "road_edge"
            hit_id = None
            hit_error = float("inf")
            for x, y, radius, kind, obstacle_id in obstacle_records:
                relative = np.array([x, y]) - origin
                projection = float(np.dot(relative, direction))
                perpendicular = float(np.dot(relative, relative) - projection * projection)
                effective_radius = radius + 0.5
                if projection < 0.0 or perpendicular > effective_radius * effective_radius:
                    continue
                actual_distance = projection - math.sqrt(max(0.0, effective_radius**2 - perpendicular))
                error = abs(actual_distance - measured_distance)
                if error < hit_error and error <= max(0.65, self.gaussian_noise * self.config.lidar.max_range):
                    hit_error, hit_kind, hit_id = error, kind, obstacle_id
            if measured_distance >= self.config.lidar.max_range - 1e-3:
                hit_kind, hit_id = "max_range", None
            endpoint = origin + direction * measured_distance
            records.append({"beam": beam_index, "distance": measured_distance, "point": endpoint, "kind": hit_kind, "object_id": hit_id})
        return records

    def _get_observation(self) -> np.ndarray:
        position = np.array([self.ego_vehicle.x, self.ego_vehicle.y], dtype=float)
        obstacles = self._all_obstacles()
        self.last_lidar_raw = self.lidar.scan(
            self.ego_vehicle.x,
            self.ego_vehicle.y,
            self.ego_vehicle.heading,
            obstacles=[(x, y, radius) for x, y, radius, _, _ in obstacles],
        )
        if self.fault_schedule is not None:
            step_idx = self.fault_step
            self.fault_step += 1
            readings = self.last_lidar_raw.copy()
            if "noise" in self.fault_schedule:
                noise_seq = self.fault_schedule["noise"]
                noise = noise_seq[step_idx % len(noise_seq)]
                readings = np.clip(readings + noise, 0.0, 1.0)
            if "dropout" in self.fault_schedule:
                drop_seq = self.fault_schedule["dropout"]
                mask = drop_seq[step_idx % len(drop_seq)]
                readings[~mask] = 1.0
            readings = np.clip(readings, 0.0, 1.0)
        else:
            readings = apply_sensor_degradation(
                self.last_lidar_raw,
                gaussian=self.gaussian_noise,
                dropout=self.beam_dropout,
                sector=self.sector_dropout,
                rng=self._rng,
            )
        self.last_lidar_detections = self._lidar_detection_records(position, self.ego_vehicle.heading, readings, obstacles)
        _, progress, route_direction = self._route_position(
            self.ego_route, position, getattr(self, "_previous_route_progress", None)
        )
        if self.legacy_policy_compatibility:
            _, nearest_road, nearest_point, tangent = self.road_network.nearest_road(position)
            normal = np.array([-tangent[1], tangent[0]])
            cte = float(np.dot(position - nearest_point, normal))
            normalized_cte = cte / max(nearest_road.width / 2.0, 1e-6)
        else:
            cte = self._signed_route_cte(position, getattr(self, "_previous_route_progress", None))
            normalized_cte = cte / 4.0
        heading_error = math.atan2(
            math.sin(self.ego_vehicle.heading - math.atan2(route_direction[1], route_direction[0])),
            math.cos(self.ego_vehicle.heading - math.atan2(route_direction[1], route_direction[0])),
        )
        state = np.array([
            np.clip(self.ego_vehicle.velocity / self.config.vehicle.max_speed, 0.0, 1.0),
            np.clip(self.ego_vehicle.steering_angle / max(self.config.vehicle.max_steering_angle, 1e-6), -1.0, 1.0),
            np.clip(normalized_cte, -1.0, 1.0),
            heading_error / math.pi,
            np.clip(progress, 0.0, 1.0),
        ], dtype=np.float32)
        observation = np.concatenate([np.clip(readings, 0.0, 1.0).astype(np.float32), state]).astype(np.float32)
        if self.legacy_policy_compatibility:
            return np.clip(observation, 0.0, 1.0).astype(np.float32)
        destination = np.asarray(self.ego_route.points[-1], dtype=float)
        to_destination = destination - position
        destination_distance = float(np.linalg.norm(to_destination))
        destination_bearing = self._wrap_angle(math.atan2(to_destination[1], to_destination[0]) - self.ego_vehicle.heading)
        maneuver_angle, maneuver_distance = self._next_maneuver_features(progress)
        light, light_distance = self._nearest_light(position, self.ego_vehicle.heading, max_distance=18.0)
        signal_state = light.state_for_heading(self.ego_vehicle.heading) if light is not None else "none"
        signal_one_hot = [float(signal_state == state_name) for state_name in ("red", "yellow", "green", "none")]
        if self.pedestrians:
            forward = np.array([math.cos(self.ego_vehicle.heading), math.sin(self.ego_vehicle.heading)])
            left = np.array([-forward[1], forward[0]])
            nearest_pedestrian = min(self.pedestrians, key=lambda ped: float(np.linalg.norm(ped.position - position)))
            pedestrian_delta = nearest_pedestrian.position - position
            pedestrian_distance = float(np.linalg.norm(pedestrian_delta))
            pedestrian_longitudinal = float(np.dot(pedestrian_delta, forward))
            pedestrian_lateral = float(np.dot(pedestrian_delta, left))
            pedestrian_present = 1.0
        else:
            pedestrian_distance, pedestrian_longitudinal, pedestrian_lateral, pedestrian_present = 30.0, 0.0, 0.0, 0.0
        map_points = np.asarray(list(self.urban_map.nodes.values()), dtype=float)
        map_diagonal = max(float(np.linalg.norm(np.ptp(map_points, axis=0))), 1.0)
        navigation = np.asarray([
            np.clip(destination_distance / map_diagonal, 0.0, 1.0),
            destination_bearing / math.pi,
            maneuver_angle / math.pi,
            np.clip(maneuver_distance / 60.0, 0.0, 1.0),
            *signal_one_hot,
            np.clip((light_distance if light_distance is not None else 18.0) / 18.0, 0.0, 1.0),
            np.clip(pedestrian_distance / 30.0, 0.0, 1.0),
            np.clip(pedestrian_longitudinal / 30.0, -1.0, 1.0),
            np.clip(pedestrian_lateral / 15.0, -1.0, 1.0),
            pedestrian_present,
        ], dtype=np.float32)
        observation = np.concatenate([observation, navigation]).astype(np.float32)
        return observation

    def _signed_route_cte(self, position: np.ndarray, progress_hint: float | None) -> float:
        """Return signed lateral error against the locally tracked route segment."""
        points = self._ego_route_points
        segments = self._ego_route_segments
        lengths = self._ego_route_segment_lengths
        hint_distance = None if progress_hint is None else float(np.clip(progress_hint, 0.0, 1.0)) * self.ego_route.length
        minimum = max(0.0, hint_distance - 4.0) if hint_distance is not None else 0.0
        maximum = min(self.ego_route.length, hint_distance + 12.0) if hint_distance is not None else self.ego_route.length
        fractions = np.clip(np.einsum("ij,ij->i", np.asarray(position) - points[:-1], segments)
                            / np.maximum(lengths ** 2, 1e-9), 0.0, 1.0)
        projected = points[:-1] + fractions[:, None] * segments
        distances = np.linalg.norm(np.asarray(position) - projected, axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(lengths[:-1])))
        candidate_progress = cumulative + fractions * lengths
        mask = (candidate_progress >= minimum - 1e-6) & (candidate_progress <= maximum + 1e-6)
        if not np.any(mask):
            mask = np.ones(len(lengths), dtype=bool)
        indices = np.flatnonzero(mask)
        best_index = int(indices[np.argmin(distances[indices])])
        tangent = segments[best_index] / max(float(lengths[best_index]), 1e-9)
        offset = np.asarray(position) - projected[best_index]
        return float(tangent[0] * offset[1] - tangent[1] * offset[0])

    def _cache_ego_route_geometry(self) -> None:
        self._ego_route_points = np.asarray(self.ego_route.points, dtype=float)
        self._ego_route_segments = np.diff(self._ego_route_points, axis=0)
        self._ego_route_segment_lengths = np.linalg.norm(self._ego_route_segments, axis=1)
        self._ego_route_cumulative = np.concatenate(([0.0], np.cumsum(self._ego_route_segment_lengths)))

    def _next_maneuver_features(self, progress: float) -> tuple[float, float]:
        """Upcoming signed bend angle and route distance to it; straight routes use the goal."""
        points = self._ego_route_points
        current_distance = float(np.clip(progress, 0.0, 1.0)) * self.ego_route.length
        cumulative = self._ego_route_cumulative
        previous_direction = None
        for index, (start, end) in enumerate(zip(points, points[1:])):
            segment = end - start
            length = float(np.linalg.norm(segment))
            if length <= 1e-9:
                continue
            direction = segment / length
            if previous_direction is not None and cumulative[index] >= current_distance:
                angle = math.atan2(
                    previous_direction[0] * direction[1] - previous_direction[1] * direction[0],
                    float(np.dot(previous_direction, direction)),
                )
                if abs(angle) >= 0.45:
                    return angle, max(0.0, float(cumulative[index] - current_distance))
            previous_direction = direction
        return 0.0, max(0.0, float(self.ego_route.length - current_distance))

    @staticmethod
    def _decode_throttle(command: float) -> tuple[float, float]:
        """Decode normalized continuous longitudinal control in [-1, 1].

        This piecewise-linear signed map is continuous: -1 is full brake,
        zero coasts, and +1 is full throttle. Legacy DQN commands use their
        separate v2 decoder so their discrete meanings are never reinterpreted.
        """
        command = float(np.clip(command, -1.0, 1.0))
        if command > 0.0:
            return command, 0.0
        if command < 0.0:
            return 0.0, -command
        return 0.0, 0.0

    @staticmethod
    def _decode_dqn_longitudinal(command: float) -> tuple[float, float]:
        """Preserve the established 42-action DQN throttle/brake mapping."""
        command = float(np.clip(command, 0.0, 1.0))
        if command < 0.2:
            return 0.0, float(np.clip((0.2 - command) / 0.2, 0.0, 1.0))
        return float(np.clip((command - 0.2) / 0.8, 0.0, 1.0)), 0.0

    def _nearest_light(self, position: np.ndarray, heading: float, max_distance: float = 9.0):
        candidates = []
        for node, light in self.traffic_lights.items():
            delta = np.array([light.x, light.y]) - position
            distance = float(np.linalg.norm(delta))
            if distance > max_distance or float(np.dot(delta, [math.cos(heading), math.sin(heading)])) < 0.0:
                continue
            candidates.append((distance, light))
        if not candidates:
            return None, None
        distance, light = min(candidates, key=lambda item: item[0])
        return light, distance

    def _pedestrian_walk_allowed(self, pedestrian: Pedestrian) -> bool:
        nearby_vehicles = [self.ego_vehicle, *(npc.vehicle for npc in self.traffic_vehicles)]
        if any(
            vehicle.velocity > 0.7
            and np.linalg.norm(np.array([vehicle.x, vehicle.y]) - pedestrian.position) < 8.0
            for vehicle in nearby_vehicles
        ):
            return False
        for light in self.traffic_lights.values():
            if math.hypot(light.x - pedestrian.position[0], light.y - pedestrian.position[1]) < 18.0:
                return light.walk_allowed
        return True

    def _step_pedestrians(self) -> None:
        for pedestrian in self.pedestrians:
            pedestrian.step(0.1, self._pedestrian_walk_allowed(pedestrian))

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def _controller(self, actor: Vehicle, route: PlannedRoute, waypoint_index: int):
        points = route.points
        while waypoint_index < len(points) - 1 and np.linalg.norm(points[waypoint_index] - [actor.x, actor.y]) < 3.0:
            waypoint_index += 1
        target = points[waypoint_index]
        desired_heading = math.atan2(target[1] - actor.y, target[0] - actor.x)
        error = self._wrap_angle(desired_heading - actor.heading)
        steering = float(np.clip(1.5 * error, -1.0, 1.0))
        return steering, waypoint_index

    def rule_based_action(self) -> np.ndarray:
        """Route-following fallback for demonstrations when a trained policy is unsuitable."""
        steering, self.ego_waypoint_index = self._controller(
            self.ego_vehicle, self.ego_route, self.ego_waypoint_index
        )
        target_speed = 5.0 if self.traffic_density == "low" else 6.0 if self.traffic_density == "medium" else 7.0
        goal_distance = float(np.linalg.norm(
            np.asarray(self.ego_route.points[-1]) - np.asarray([self.ego_vehicle.x, self.ego_vehicle.y])
        ))
        if goal_distance < 18.0:
            target_speed = min(target_speed, math.sqrt(max(0.0, 2.0 * 4.0 * max(goal_distance - 1.0, 0.0))))
        speed_error = target_speed - self.ego_vehicle.velocity
        if speed_error < -0.2:
            longitudinal_command = -float(np.clip(-speed_error / 3.0, 0.0, 1.0))
        else:
            longitudinal_command = float(np.clip(speed_error * 0.3, 0.0, 1.0))
        light, distance = self._nearest_light(
            np.array([self.ego_vehicle.x, self.ego_vehicle.y]), self.ego_vehicle.heading
        )
        if light is not None and light.state_for_heading(self.ego_vehicle.heading) != "green" and distance < 8.0:
            longitudinal_command = -1.0
        return np.asarray([steering, longitudinal_command], dtype=np.float32)

    def _obstacle_avoidance(self, steering: float) -> tuple[float, bool]:
        """Steer toward the side with the most room around a near-term obstruction."""
        self.last_avoiding = None
        position = np.array([self.ego_vehicle.x, self.ego_vehicle.y], dtype=float)
        forward = np.array([math.cos(self.ego_vehicle.heading), math.sin(self.ego_vehicle.heading)])
        left = np.array([-forward[1], forward[0]])
        obstacles = self._all_obstacles()
        threats = []
        for x, y, radius, kind, object_id in obstacles:
            delta = np.array([x, y], dtype=float) - position
            longitudinal = float(np.dot(delta, forward))
            lateral = float(np.dot(delta, left))
            if 0.0 < longitudinal < 14.0 and abs(lateral) < radius + 3.0:
                threats.append((longitudinal, lateral, x, y, radius, kind, object_id))
        active_side = None
        if self._active_avoidance is not None:
            active_kind, active_id, active_side = self._active_avoidance
            active_obstacle = next(
                (item for item in obstacles if item[3] == active_kind and item[4] == active_id), None
            )
            if active_obstacle is None:
                self._active_avoidance = None
            else:
                x, y, radius, kind, object_id = active_obstacle
                delta = np.array([x, y], dtype=float) - position
                longitudinal = float(np.dot(delta, forward))
                lateral = float(np.dot(delta, left))
                passed = longitudinal < -1.0 or lateral * active_side <= -(radius + 1.7)
                if passed:
                    self._active_avoidance = None
                elif not any(item[5] == kind and item[6] == object_id for item in threats):
                    threats.append((max(0.01, longitudinal), lateral, x, y, radius, kind, object_id))
        if not threats:
            return steering, False

        _, lateral, x, y, radius, kind, object_id = min(threats, key=lambda item: item[0])
        self.last_avoiding = kind
        side_clearance = radius + (1.7 if kind != "vehicle" else 3.0)
        candidates = []
        for side in (1.0, -1.0):
            lookahead = min(max(float(np.dot(np.array([x, y]) - position, forward)), 2.0), 5.0)
            target = np.array([x, y], dtype=float) + left * side * side_clearance
            road_distance, road, _, _ = self.road_network.nearest_road(target)
            road_excess = max(0.0, road_distance - road.width / 2.0 - 0.5)
            if road_excess > 0.0:
                target = position + forward * lookahead + left * side * side_clearance
                road_distance, road, _, _ = self.road_network.nearest_road(target)
                road_excess = max(0.0, road_distance - road.width / 2.0 - 0.5)
            clearances = []
            for other_x, other_y, other_radius, other_kind, other_id in obstacles:
                if other_kind == kind and other_id == object_id:
                    continue
                required = other_radius + (1.1 if other_kind not in ("vehicle", "pedestrian") else 1.4)
                clearances.append(float(np.linalg.norm(target - [other_x, other_y])) - required)
            clearance = min(clearances, default=10.0)
            # The score favors clearance, with a strong penalty for leaving the road.
            candidates.append((clearance - 5.0 * road_excess, side))

        # Prefer the side with more room; on a tie, pass right of a centered hazard.
        candidate_sides = {candidate_side for _, candidate_side in candidates}
        if active_side in candidate_sides and self._active_avoidance is not None:
            side = active_side
        else:
            _, side = max(candidates, key=lambda item: (item[0], item[1] if abs(lateral) > 0.1 else -item[1]))
        self._active_avoidance = (kind, object_id, side)
        # A direct steering command prevents the route follower's saturated turn
        # from canceling the avoidance maneuver.
        return float(side * 0.9), False

    def _npc_step(self, npc: UrbanTrafficVehicle) -> None:
        steering, npc.waypoint_index = self._controller(npc.vehicle, npc.route, npc.waypoint_index)
        target_speed = npc.target_speed
        position = np.array([npc.vehicle.x, npc.vehicle.y])
        heading = npc.vehicle.heading
        light, distance = self._nearest_light(position, heading)
        brake = 0.0
        if light is not None and light.state_for_heading(heading) != "green" and distance is not None:
            target_speed = min(target_speed, max(0.0, distance - 2.5))
            if distance < 3.0:
                brake = 1.0
        nearby_vehicles = [self.ego_vehicle, *(other.vehicle for other in self.traffic_vehicles if other is not npc)]
        for other_vehicle in nearby_vehicles:
            delta = np.array([other_vehicle.x - npc.vehicle.x, other_vehicle.y - npc.vehicle.y])
            distance_to_other = float(np.linalg.norm(delta))
            forward = float(np.dot(delta, [math.cos(heading), math.sin(heading)]))
            if 0.0 < forward < 7.0 and distance_to_other < 7.0:
                target_speed = min(target_speed, max(0.0, distance_to_other - 2.5))
                if distance_to_other < 3.0:
                    brake = 1.0
        for obstacle_x, obstacle_y, radius, _, _ in self._all_obstacles():
            if obstacle_x == npc.vehicle.x and obstacle_y == npc.vehicle.y:
                continue
            delta = np.array([obstacle_x - npc.vehicle.x, obstacle_y - npc.vehicle.y])
            distance_to_obstacle = float(np.linalg.norm(delta))
            forward = float(np.dot(delta, [math.cos(heading), math.sin(heading)]))
            if 0.0 < forward < radius + 5.0 and distance_to_obstacle < radius + 5.0:
                target_speed = 0.0
                if distance_to_obstacle < radius + 2.0:
                    brake = 1.0
        throttle = float(np.clip((target_speed - npc.vehicle.velocity) * 0.45, 0.0, 1.0))
        npc.vehicle.step(steering, throttle, dt=0.1, brake=brake)
        if np.linalg.norm(np.asarray(npc.route.points[-1]) - [npc.vehicle.x, npc.vehicle.y]) < 3.0:
            new_start = npc.route.nodes[-1]
            goals = [node for node in self.urban_map.destinations if node != new_start]
            if goals:
                for _ in range(len(goals)):
                    new_goal = goals[int(self._rng.integers(0, len(goals)))]
                    try:
                        npc.route = self._make_route(new_start, new_goal)
                        npc.waypoint_index = min(1, len(npc.route.points) - 1)
                        break
                    except ValueError:
                        continue

    def _ego_control(self, action) -> tuple[float, float, float]:
        if self.algorithm == "dqn":
            raw_action = int(np.asarray(action).item())
        else:
            raw_action = tuple(float(value) for value in np.asarray(action, dtype=np.float32).reshape(2))
        self.last_raw_policy_action = raw_action
        if self.algorithm == "dqn":
            index = int(np.asarray(action).item())
            action_set = DQNDrivingEnv.DISCRETE_ACTIONS if self.legacy_policy_compatibility else URBAN_DQN_ACTIONS
            steering, throttle_command = action_set[index]
        else:
            steering, throttle_command = np.asarray(action, dtype=np.float32).reshape(2)
        policy_action = (float(steering), float(throttle_command))
        overrides = []
        steering = float(np.clip(steering, -1.0, 1.0))
        if self.algorithm == "dqn" and not self.legacy_policy_compatibility:
            throttle, brake = self._decode_dqn_longitudinal(throttle_command)
        elif self.legacy_policy_compatibility:
            throttle, brake = float(np.clip(throttle_command, 0.0, 1.0)), 0.0
        else:
            throttle, brake = self._decode_throttle(throttle_command)
        requested_steering = steering
        steering, blocked = self._obstacle_avoidance(steering)
        if self.last_avoiding is not None and abs(steering - requested_steering) > 1e-6:
            overrides.append("obstacle_steering")
        if blocked:
            overrides.append("obstacle_braking")
            self.last_safety_overrides = tuple(overrides)
            self.last_policy_action = policy_action
            self.last_applied_controls = (steering, 0.0, 1.0)
            return steering, 0.0, 1.0
        position = np.array([self.ego_vehicle.x, self.ego_vehicle.y])
        light, light_distance = self._nearest_light(position, self.ego_vehicle.heading)
        if light is not None and light.state_for_heading(self.ego_vehicle.heading) != "green" and light_distance is not None:
            if light_distance < 7.0:
                throttle, brake = 0.0, 1.0
                overrides.append("traffic_signal_braking")
        forward = np.array([math.cos(self.ego_vehicle.heading), math.sin(self.ego_vehicle.heading)])
        for x, y, radius, _, _ in self._all_obstacles():
            delta = np.array([x, y]) - position
            distance = float(np.linalg.norm(delta))
            lateral_clearance = abs(float(np.dot(delta, np.array([-forward[1], forward[0]]))))
            if (0.0 < distance < radius + 4.2
                    and float(np.dot(delta / distance, forward)) > 0.55
                    and lateral_clearance < radius + 1.1):
                throttle, brake = 0.0, 1.0
                if "obstacle_braking" not in overrides:
                    overrides.append("obstacle_braking")
                break
        self.last_safety_overrides = tuple(overrides)
        self.last_policy_action = policy_action
        self.last_applied_controls = (steering, throttle, brake)
        return steering, throttle, brake

    def _red_light_crossed(self, previous_position: np.ndarray, position: np.ndarray, heading: float) -> bool:
        """Count one red-light stop-line crossing per signal and episode."""
        forward = np.array([math.cos(heading), math.sin(heading)])
        for signal_id, light in self.traffic_lights.items():
            if signal_id in self._violated_signal_ids or light.state_for_heading(heading) != "red":
                continue
            signal_position = np.array([light.x, light.y])
            previous_delta = signal_position - previous_position
            current_distance = float(np.linalg.norm(signal_position - position))
            if (
                float(np.linalg.norm(previous_delta)) > 2.5
                and current_distance <= 2.5
                and float(np.dot(previous_delta, forward)) > 0.0
            ):
                self._violated_signal_ids.add(signal_id)
                return True
        return False

    def _collisions(self) -> tuple[bool, bool, int]:
        ego = np.array([self.ego_vehicle.x, self.ego_vehicle.y])
        collision = False
        pedestrian_collision = False
        safety_event = 0
        for obstacle in self.static_obstacles:
            if np.linalg.norm(ego - [obstacle.x, obstacle.y]) <= obstacle.radius + 1.1:
                collision = True
        for npc in self.traffic_vehicles:
            distance = float(np.linalg.norm(ego - [npc.vehicle.x, npc.vehicle.y]))
            if distance <= 2.4:
                collision = True
        for pedestrian in self.pedestrians:
            distance = float(np.linalg.norm(ego - pedestrian.position))
            if distance <= pedestrian.radius + 0.9:
                collision = True
                pedestrian_collision = True
            elif distance <= 2.5:
                safety_event += 1
        return collision, pedestrian_collision, safety_event

    def step(self, action):
        if self.episode_done:
            raise RuntimeError("Episode has ended; call reset() to start a new episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Action is outside the declared action space: {action!r}")
        previous_position = np.array([self.ego_vehicle.x, self.ego_vehicle.y], dtype=float)
        for light in self.traffic_lights.values():
            light.step(0.1)
        self._step_pedestrians()
        for npc in self.traffic_vehicles:
            self._npc_step(npc)
        steering, throttle, brake = self._ego_control(action)
        self.ego_vehicle.step(steering, throttle, dt=0.1, brake=brake)
        position = np.array([self.ego_vehicle.x, self.ego_vehicle.y])
        traffic_light_violation = self._red_light_crossed(previous_position, position, self.ego_vehicle.heading)
        if traffic_light_violation:
            self.traffic_light_violation_count += 1
        for override in self.last_safety_overrides:
            self.safety_override_counts[override] += 1
        collision, pedestrian_collision, safety_event = self._collisions()
        edge_clearance = self.road_network.edge_clearance(position)
        offroad = edge_clearance > 1.0
        self.offroad = bool(offroad)
        self.collision_count += int(collision)
        self.pedestrian_safety_events += safety_event
        self.episode_steps += 1
        _, route_progress, route_heading = self._route_position(
            self.ego_route, position, self._previous_route_progress
        )
        destination = np.asarray(self.ego_route.points[-1])
        route_distance = float(np.linalg.norm(position - destination))
        endpoint_direction = self.ego_route.points[-1] - self.ego_route.points[-2]
        endpoint_direction /= max(float(np.linalg.norm(endpoint_direction)), 1e-9)
        passed_destination = float(np.dot(position - destination, endpoint_direction)) > 1.5
        route_complete = bool(route_progress >= 0.98 and route_distance <= 2.5 and self.ego_vehicle.velocity <= 1.0)
        destination_overshoot = bool(not route_complete and route_progress >= 0.98 and (passed_destination or (route_distance > 3.0 and float(np.dot(position - destination, endpoint_direction)) > 0.0)))
        cte = self._signed_route_cte(position, self._previous_route_progress)
        heading_error = abs(self._wrap_angle(self.ego_vehicle.heading - math.atan2(route_heading[1], route_heading[0])))
        previous_progress = getattr(self, "_previous_route_progress", route_progress)
        progress_delta = route_progress - previous_progress
        self._previous_route_progress = route_progress
        safety_blocked = any(name in self.last_safety_overrides for name in ("obstacle_braking", "traffic_signal_braking"))
        light_at_pos, _ = self._nearest_light(position, self.ego_vehicle.heading, max_distance=18.0)
        signal_at_pos = light_at_pos.state_for_heading(self.ego_vehicle.heading) if light_at_pos else "none"
        is_stationary = self.ego_vehicle.velocity < 0.15 and progress_delta <= 1e-5
        is_legitimate_wait = (
            safety_blocked
            or (signal_at_pos in ("red", "yellow"))
            or (safety_event > 0)
        )
        if is_stationary and not is_legitimate_wait and not route_complete:
            self._stationary_steps += 1
        else:
            self._stationary_steps = 0
        stalled = bool(self._stationary_steps >= 60)
        unsafe_or_should_stop = (safety_blocked or collision or offroad
                                 or pedestrian_collision or safety_event > 0 or traffic_light_violation)
        reward_components = {
            "route_progress": 50.0 * progress_delta,
            "road_alignment": -0.12 * abs(cte),
            "heading_alignment": -0.2 * heading_error,
            "safe_speed": 0.0 if unsafe_or_should_stop else 0.25 * min(self.ego_vehicle.velocity, 5.0),
            "destination_success": 100.0 if route_complete else 0.0,
            "destination_overshoot": -60.0 if destination_overshoot else 0.0,
            "collision": -100.0 if collision else 0.0,
            "offroad": -50.0 if offroad else 0.0,
            "pedestrian_contact": -30.0 if pedestrian_collision else 0.0,
            "pedestrian_near_miss": -2.0 * safety_event,
            "no_progress_time_cost": (
                -0.02 if progress_delta <= 1e-6 and not unsafe_or_should_stop and not route_complete else 0.0
            ),
            "unnecessary_braking": (
                -0.02 * brake if brake > 0.0 and not unsafe_or_should_stop and not route_complete else 0.0
            ),
            "stall_penalty": -60.0 if stalled else 0.0,
            # A red-light violation is more serious than a near miss and less severe than contact/off-road failure.
            "red_light_violation": -25.0 if traffic_light_violation else 0.0,
        }
        if not route_complete and route_progress >= 0.94:
            target_goal_speed = math.sqrt(max(0.0, 2.0 * 3.5 * max(route_distance - 1.0, 0.0)))
            reward_components["destination_speed"] = -0.08 * abs(self.ego_vehicle.velocity - min(target_goal_speed, 4.0))
        reward = float(sum(reward_components.values()))
        self.episode_reward += reward
        terminated = bool(collision or offroad or route_complete or destination_overshoot or stalled)
        truncated = self.episode_steps >= self.max_steps
        observation = self._get_observation()
        light, _ = self._nearest_light(position, self.ego_vehicle.heading, max_distance=18.0)
        traffic_light_state = light.state_for_heading(self.ego_vehicle.heading) if light else "none"
        info = {
            "map_id": self.map_id,
            "route": self.ego_route.nodes,
            "destination": self.ego_goal,
            "route_progress": route_progress,
            "route_complete": route_complete,
            "destination_distance": route_distance,
            "destination_overshoot": destination_overshoot,
            "stalled": stalled,
            "cte": cte,
            "collision": collision,
            "collision_count": self.collision_count,
            "pedestrian_collision": pedestrian_collision,
            "pedestrian_safety_events": self.pedestrian_safety_events,
            "traffic_light_violation": traffic_light_violation,
            "traffic_light_violation_count": self.traffic_light_violation_count,
            "safety_overrides": self.last_safety_overrides,
            "safety_override_reason": ",".join(self.last_safety_overrides) if self.last_safety_overrides else "none",
            "safety_override_counts": dict(self.safety_override_counts),
            "policy_action": self.last_policy_action,
            "original_action": self.last_policy_action,
            "raw_policy_action": self.last_raw_policy_action,
            "applied_controls": self.last_applied_controls,
            "final_controls": self.last_applied_controls,
            "reward_components": reward_components,
            "offroad": self.offroad,
            "traffic_light_state": traffic_light_state,
            "speed": self.ego_vehicle.velocity,
            "reward": reward,
            "scenario": self.traffic_density,
            "avoiding": self.last_avoiding,
            "terminated": terminated,
            "truncated": truncated,
        }
        self.episode_done = terminated or truncated
        self.current_info = info
        return observation, float(reward), terminated, truncated, info

    def render(self):
        return {
            "map": self.urban_map,
            "ego": self.ego_vehicle,
            "traffic": self.traffic_vehicles,
            "pedestrians": self.pedestrians,
            "obstacles": self.static_obstacles,
            "signals": self.traffic_lights,
            "lidar": self.last_lidar_detections,
            "route": self.ego_route,
            "info": self.current_info,
        }

    def close(self):
        return None
