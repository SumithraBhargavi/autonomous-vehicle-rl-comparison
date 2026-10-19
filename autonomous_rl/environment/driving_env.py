from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from autonomous_rl.config import DEFAULT_CONFIG, ROAD_CONDITIONS, SCENARIO_LIBRARY, TRACK_LIBRARY, TrainingConfig
from autonomous_rl.environment.lidar import LidarSensor
from autonomous_rl.environment.reward import compute_reward
from autonomous_rl.environment.sensor_degradation import apply_sensor_degradation
from autonomous_rl.environment.traffic import TrafficManager
from autonomous_rl.environment.track import Track
from autonomous_rl.environment.vehicle import Vehicle


class DrivingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, config: TrainingConfig | None = None, track_type: str = "medium", seed: int | None = None):
        self.config = config or DEFAULT_CONFIG
        self.config.track.track_type = track_type
        self.track = Track.from_config(self.config.track)
        self.vehicle = Vehicle(self.config.vehicle, x=self.config.track.start_x, y=self.config.track.start_y, heading=self.config.track.start_heading)
        self.lidar = LidarSensor(self.config.lidar, self.track)
        self.config.traffic.enabled = bool(self.config.use_traffic)
        self.traffic = TrafficManager(self.track, self.config.traffic, rng=np.random.default_rng(self.config.random_seed))
        self.max_steps = 250
        self.episode_steps = 0
        self.prev_progress = 0.0
        self.last_reward_components: dict[str, float] = {}
        self.scenario: dict[str, Any] = {}
        self._rng = np.random.default_rng(seed if seed is not None else self.config.random_seed)
        self.degradation = self.config.sensor_degradation

        self.action_space = spaces.Box(low=np.array([-1.0, 0.0], dtype=np.float32), high=np.array([1.0, 1.0], dtype=np.float32), dtype=np.float32)
        obs_size = self.config.lidar.num_beams + 5
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32)

    def _set_scenario(self, seed: int | None = None, options: dict[str, Any] | None = None):
        options = options or {}
        scenario_name = options.get("scenario_name", getattr(self.config, "scenario_name", None))

        if scenario_name and scenario_name in SCENARIO_LIBRARY:
            spec = SCENARIO_LIBRARY[scenario_name]
            track_id = str(options.get("track_id", spec.get("track_id", self.config.track.track_id or "TRACK_02"))).upper()
            track_set = spec.get("track_set", TRACK_LIBRARY.get(track_id, {}).get("track_set", "train"))
            traffic_density = options.get("traffic_density", spec.get("traffic_density", "low"))
            friction = options.get("friction", spec.get("road_condition", "NORMAL"))
            gaussian = float(options.get("gaussian_noise", spec.get("gaussian_noise", 0.0)))
            dropout = float(options.get("beam_dropout", spec.get("beam_dropout", 0.0)))
            sector = float(options.get("sector_dropout", spec.get("sector_dropout", 0.0)))
            scenario = {
                "scenario_name": scenario_name,
                "track_id": track_id,
                "track_set": track_set,
                "friction": friction,
                "traffic_density": traffic_density,
                "gaussian_noise": gaussian,
                "beam_dropout": dropout,
                "sector_dropout": sector,
            }
        elif scenario_name and scenario_name not in ("RANDOM", "PROCEDURAL"):
            track_id = str(options.get("track_id", self.config.track.track_id or "TRACK_02")).upper()
            scenario = {
                "scenario_name": scenario_name,
                "track_id": track_id,
                "track_set": self.config.track.track_set or "train",
                "friction": options.get("friction", getattr(self.config.vehicle, "road_condition", "NORMAL")),
                "traffic_density": options.get("traffic_density", self.config.traffic.density),
                "gaussian_noise": float(options.get("gaussian_noise", self.config.sensor_degradation.gaussian_noise)),
                "beam_dropout": float(options.get("beam_dropout", self.config.sensor_degradation.beam_dropout)),
                "sector_dropout": float(options.get("sector_dropout", self.config.sensor_degradation.sector_dropout)),
            }
        else:
            scenario_seed = int(self._rng.integers(0, 2**31 - 1) if seed is None else seed)
            scenario = self.config.generate_scenario(seed=scenario_seed, track_set=self.config.track.track_set)

        self.scenario = scenario
        self.config.traffic.density = scenario.get("traffic_density", self.config.traffic.density)
        self.config.vehicle.friction = ROAD_CONDITIONS.get(scenario.get("friction", "NORMAL"), 1.0)
        self.config.vehicle.road_condition = scenario.get("friction", "NORMAL")
        self.config.sensor_degradation.gaussian_noise = float(scenario.get("gaussian_noise", self.config.sensor_degradation.gaussian_noise))
        self.config.sensor_degradation.beam_dropout = float(scenario.get("beam_dropout", self.config.sensor_degradation.beam_dropout))
        self.config.sensor_degradation.sector_dropout = float(scenario.get("sector_dropout", self.config.sensor_degradation.sector_dropout))
        self.degradation = self.config.sensor_degradation
        track_id = str(scenario.get("track_id", self.config.track.track_id or "TRACK_02")).upper()
        track_cfg = self.config.track
        track_cfg.track_id = track_id
        track_cfg.track_set = scenario.get("track_set", track_cfg.track_set or "train")
        track_cfg.track_type = TRACK_LIBRARY.get(track_id, {}).get("track_type", track_cfg.track_type)
        track_cfg.width = float(TRACK_LIBRARY.get(track_id, {}).get("width", track_cfg.width))
        track_cfg.radius = float(TRACK_LIBRARY.get(track_id, {}).get("radius", track_cfg.radius))
        track_cfg.amplitude = float(TRACK_LIBRARY.get(track_id, {}).get("amplitude", track_cfg.amplitude))

        if self.track is None or getattr(self.track, "track_id", None) != track_id:
            self.track = Track.from_config(track_cfg)
            self.lidar = LidarSensor(self.config.lidar, self.track)
        self.config.traffic.enabled = bool(self.config.use_traffic and self.config.traffic.vehicle_count > 0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self.episode_steps = 0
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._set_scenario(seed=seed, options=options)

        start_progress = float(self._rng.uniform(0.02, 0.30))
        point = self.track.sample_point(start_progress)
        tangent = self.track.sample_tangent(start_progress)
        normal = np.array([-tangent[1], tangent[0]])
        start_x = float(point[0] + normal[0] * self._rng.uniform(-0.5, 0.5))
        start_y = float(point[1] + normal[1] * self._rng.uniform(-0.5, 0.5))
        start_heading = float(math.atan2(tangent[1], tangent[0])) + self._rng.uniform(-0.25, 0.25)

        self.vehicle.reset(start_x, start_y, start_heading, velocity=2.5)
        self.traffic = TrafficManager(self.track, self.config.traffic, rng=self._rng)
        self.prev_progress = self.track.progress(np.array([self.vehicle.x, self.vehicle.y]))
        return self._get_observation(), {}

    def _get_observation(self):
        raw_lidar = self.lidar.scan(
            self.vehicle.x,
            self.vehicle.y,
            self.vehicle.heading,
            obstacles=self.traffic.as_points(),
        )
        degraded_lidar = apply_sensor_degradation(
            raw_lidar,
            gaussian=self.degradation.gaussian_noise,
            dropout=self.degradation.beam_dropout,
            sector=self.degradation.sector_dropout,
            bias=self.degradation.bias,
            outlier_rate=self.degradation.outlier_rate,
            temporal_failure=self.degradation.temporal_failure,
            rng=self._rng,
        )

        _, _, _, normal = self.track.nearest_point(np.array([self.vehicle.x, self.vehicle.y]))
        heading_tangent = self.track.sample_tangent(self.prev_progress if self.prev_progress > 0.0 else 0.0)
        heading_ref = math.atan2(heading_tangent[1], heading_tangent[0])
        heading_error = np.arctan2(np.sin(self.vehicle.heading - heading_ref), np.cos(self.vehicle.heading - heading_ref))
        cte = float(np.dot(np.array([self.vehicle.x, self.vehicle.y]) - self.track.sample_point(self.prev_progress), normal))
        speed_norm = self.vehicle.velocity / max(self.config.vehicle.max_speed, 1e-6)
        steering_norm = (self.vehicle.steering_angle / max(self.config.vehicle.max_steering_angle, 1e-6))
        progress = self.track.progress(np.array([self.vehicle.x, self.vehicle.y]))

        state_vector = np.concatenate([
            degraded_lidar.astype(np.float32),
            np.array([
                speed_norm,
                steering_norm,
                cte / max(self.config.track.width, 1e-6),
                heading_error / math.pi,
                progress,
            ], dtype=np.float32),
        ])
        return np.clip(state_vector, 0.0, 1.0).astype(np.float32)

    def _compute_reward(self, collision: bool, off_track: bool, lap_completed: bool, current_progress: float | None = None):
        progress = self.track.progress(np.array([self.vehicle.x, self.vehicle.y])) if current_progress is None else current_progress
        _, _, _, normal = self.track.nearest_point(np.array([self.vehicle.x, self.vehicle.y]))
        delta = np.array([self.vehicle.x, self.vehicle.y]) - self.track.sample_point(progress)
        cte = float(np.dot(delta, normal))
        reward, components = compute_reward(
            vehicle_state=self.vehicle.state,
            track=self.track,
            prev_progress=self.prev_progress,
            current_progress=progress,
            cross_track_error=cte,
            collision=collision,
            off_track=off_track,
            lap_completed=lap_completed,
            config=self.config.reward,
            return_components=True,
        )
        self.last_reward_components = components
        return float(reward)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,):
            raise ValueError(f"Expected action shape (2,), received {action.shape}.")

        steering = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1], 0.0, 1.0))

        self.traffic.step(1.0 / 10.0)
        self.vehicle.step(steering, throttle, dt=0.1)

        progress = self.track.progress(np.array([self.vehicle.x, self.vehicle.y]))
        collision = self._check_collision()
        off_track = self.track.is_off_track(np.array([self.vehicle.x, self.vehicle.y]))
        lap_complete = bool(self.prev_progress > 0.85 and progress < 0.15)
        reward = self._compute_reward(collision, off_track, lap_complete, current_progress=progress)
        self.prev_progress = progress

        self.episode_steps += 1
        terminated = bool(collision or off_track)
        truncated = self.episode_steps >= self.max_steps or (self.vehicle.velocity < 1e-3 and self.episode_steps > 30)

        observation = self._get_observation()
        info = {
            "collision": collision,
            "off_track": off_track,
            "lap_complete": lap_complete,
            "progress": progress,
            "cte": abs(self.track.cross_track_error(np.array([self.vehicle.x, self.vehicle.y]))),
            "road_condition": self.config.vehicle.road_condition,
            "track_id": self.track.track_id,
            "traffic_density": self.config.traffic.density,
            "reward_components": self.last_reward_components,
            "scenario": self.scenario,
            "speed": float(self.vehicle.velocity),
            "steering_variation": float(abs(self.vehicle.steering_angle)),
        }
        return observation, reward, terminated, truncated, info

    def _check_collision(self):
        for ox, oy, radius in self.traffic.as_points():
            if math.hypot(self.vehicle.x - ox, self.vehicle.y - oy) <= radius + 1.2:
                return True
        return False

    def render(self, mode: str = "human"):
        width = 420
        height = 420
        image = np.zeros((height, width, 3), dtype=np.uint8)
        pts = self.track.centerline.copy()
        x_min, x_max = np.min(pts[:, 0]), np.max(pts[:, 0])
        y_min, y_max = np.min(pts[:, 1]), np.max(pts[:, 1])
        x_scale = width / max(x_max - x_min, 1e-6)
        y_scale = height / max(y_max - y_min, 1e-6)
        scale = min(x_scale, y_scale)

        for i in range(len(pts)):
            p1 = pts[i]
            p2 = pts[(i + 1) % len(pts)]
            x1 = int((p1[0] - x_min) * scale)
            y1 = int((p1[1] - y_min) * scale)
            x2 = int((p2[0] - x_min) * scale)
            y2 = int((p2[1] - y_min) * scale)
            cv2 = np.array([x1, y1], dtype=int)
            cv1 = np.array([x2, y2], dtype=int)
            image = np.asarray(image)
            cv = np.linspace(cv1, cv2, 5).astype(int)
            for point in cv:
                if 0 <= point[0] < width and 0 <= point[1] < height:
                    image[point[1], point[0]] = [120, 120, 120]

        for ox, oy, radius in self.traffic.as_points():
            px = int((ox - x_min) * scale)
            py = int((oy - y_min) * scale)
            rr = max(3, int(radius * scale))
            yy, xx = np.ogrid[:height, :width]
            mask = (xx - px) ** 2 + (yy - py) ** 2 <= rr**2
            image[mask] = [220, 60, 60]

        ego_x = int((self.vehicle.x - x_min) * scale)
        ego_y = int((self.vehicle.y - y_min) * scale)
        yy, xx = np.ogrid[:height, :width]
        mask = (xx - ego_x) ** 2 + (yy - ego_y) ** 2 <= 7**2
        image[mask] = [60, 180, 120]

        return image


class DQNDrivingEnv(DrivingEnv):
    DISCRETE_ACTIONS = [
        (steer, throttle)
        for steer in np.linspace(-1.0, 1.0, 7)
        for throttle in np.linspace(0.0, 1.0, 5)
    ]

    def __init__(self, config: TrainingConfig | None = None, track_type: str = "medium", seed: int | None = None):
        super().__init__(config=config, track_type=track_type, seed=seed)
        from gymnasium import spaces
        self.action_space = spaces.Discrete(len(self.DISCRETE_ACTIONS))

    def step(self, action):
        continuous_action = np.asarray(self.DISCRETE_ACTIONS[int(action)], dtype=np.float32)
        return super().step(continuous_action)


def make_env(config: TrainingConfig | None = None, track_type: str = "medium", algorithm: str = "ppo", seed: int | None = None):
    if algorithm.lower() == "dqn":
        return DQNDrivingEnv(config=config, track_type=track_type, seed=seed)
    return DrivingEnv(config=config, track_type=track_type, seed=seed)
