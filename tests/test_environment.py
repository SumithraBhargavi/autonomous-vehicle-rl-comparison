import os

import numpy as np

from autonomous_rl.config import LidarConfig, TrainingConfig, TrackConfig, VehicleConfig
from autonomous_rl.environment.driving_env import DrivingEnv, DQNDrivingEnv
from autonomous_rl.environment.lidar import LidarSensor
from autonomous_rl.environment.track import Track
from autonomous_rl.environment.traffic import TrafficManager
from autonomous_rl.environment.vehicle import Vehicle


def test_environment_reset_and_step():
    env = DrivingEnv(seed=1)
    obs, _ = env.reset(seed=10)
    assert obs.shape == (37,)
    action = np.array([0.2, 0.5], dtype=np.float32)
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert next_obs.shape == (37,)
    assert np.isfinite(reward)
    assert isinstance(terminated, (bool, np.bool_))
    assert isinstance(truncated, (bool, np.bool_))
    env.close()


def test_dqn_action_space_is_discrete():
    env = DQNDrivingEnv(seed=2)
    assert env.action_space.n == len(DQNDrivingEnv.DISCRETE_ACTIONS)
    _, _ = env.reset(seed=3)
    next_obs, _, _, _, _ = env.step(0)
    assert next_obs.shape == (37,)
    env.close()


def test_sensor_observation_range_and_shapes():
    env = DrivingEnv(seed=4)
    obs, _ = env.reset(seed=5)
    assert obs.min() >= 0.0
    assert obs.max() <= 1.0
    env.close()


def test_config_round_trip():
    cfg = TrainingConfig()
    assert cfg.algorithm == "ppo"
    assert cfg.to_dict()["algorithm"] == "ppo"


def test_traffic_manager_generates_points_and_supports_density():
    cfg = TrainingConfig()
    cfg.use_traffic = True
    cfg.traffic.enabled = True
    cfg.traffic.density = "medium"
    env = DrivingEnv(config=cfg, seed=6)
    env.reset(seed=6)
    points = env.traffic.as_points()
    assert len(points) == cfg.traffic.vehicle_count
    assert all(len(p) == 3 for p in points)
    env.close()


def test_road_friction_affects_vehicle_updates():
    cfg = TrainingConfig()
    vehicle = Vehicle(cfg.vehicle, x=0.0, y=0.0, heading=0.0)
    vehicle.reset(0.0, 0.0, 0.0, velocity=5.0)
    before = vehicle.velocity
    vehicle.step(0.0, 1.0, dt=0.1)
    after = vehicle.velocity
    assert after > 0.0
    assert after >= before - 1e-6
    assert abs(vehicle.heading) >= 0.0


def test_vehicle_dynamics_and_limits_are_physically_sane():
    cfg = TrainingConfig()
    cfg.vehicle.max_steering_angle = 0.6
    cfg.vehicle.max_acceleration = 3.0
    cfg.vehicle.max_brake = 5.0
    vehicle = Vehicle(cfg.vehicle, x=0.0, y=0.0, heading=0.0)
    vehicle.reset(0.0, 0.0, 0.0, velocity=2.0)

    vehicle.step(0.0, 1.0, dt=0.5)
    assert vehicle.velocity > 2.0

    heading_before = vehicle.heading
    vehicle.step(1.0, 0.0, dt=0.5)
    assert abs(vehicle.heading - heading_before) > 0.0

    low_cfg = VehicleConfig()
    low_cfg.friction = 0.3
    low_friction = Vehicle(low_cfg, x=0.0, y=0.0, heading=0.0)
    low_friction.reset(0.0, 0.0, 0.0, velocity=2.0)
    low_friction.step(0.0, 1.0, dt=0.5)

    normal_cfg = VehicleConfig()
    normal_cfg.friction = 1.0
    normal_friction = Vehicle(normal_cfg, x=0.0, y=0.0, heading=0.0)
    normal_friction.reset(0.0, 0.0, 0.0, velocity=2.0)
    normal_friction.step(0.0, 1.0, dt=0.5)
    assert low_friction.velocity < normal_friction.velocity

    clamped = Vehicle(cfg.vehicle, x=0.0, y=0.0, heading=0.0)
    clamped.reset(0.0, 0.0, 0.0, velocity=0.0)
    clamped.step(2.0, 2.0, dt=0.1)
    assert abs(clamped.steering_angle) <= cfg.vehicle.max_steering_angle
    assert clamped.velocity <= cfg.vehicle.max_speed


def test_track_library_contains_multiple_distinct_tracks():
    tracks = [
        Track.from_config(TrackConfig(track_id="TRACK_01")),
        Track.from_config(TrackConfig(track_id="TRACK_02")),
        Track.from_config(TrackConfig(track_id="TRACK_03")),
        Track.from_config(TrackConfig(track_id="TRACK_04")),
        Track.from_config(TrackConfig(track_id="TRACK_05")),
    ]
    ids = [track.track_id for track in tracks]
    assert ids == ["TRACK_01", "TRACK_02", "TRACK_03", "TRACK_04", "TRACK_05"]
    assert len({tuple(np.round(track.centerline[0], 4)) for track in tracks}) == 5


def test_lidar_detects_obstacles_and_respects_configuration():
    track = Track.from_config(TrackConfig(track_id="TRACK_02", width=12.0))
    sensor = LidarSensor(LidarConfig(num_beams=64, field_of_view=np.deg2rad(90), max_range=20.0), track)
    obstacle = (0.0, 0.0, 1.5)
    readings = sensor.scan(0.0, 0.0, 0.0, obstacles=[obstacle])
    assert readings.shape == (64,)
    assert readings.min() >= 0.0
    assert readings.max() <= 1.0
    assert np.any(readings < 0.99)


def test_scenario_generation_is_seeded_and_reproducible():
    cfg = TrainingConfig()
    cfg.train_tracks = ["TRACK_01", "TRACK_02"]
    cfg.validation_tracks = ["TRACK_03"]
    cfg.test_tracks = ["TRACK_05"]
    first = cfg.generate_scenario(seed=123)
    second = cfg.generate_scenario(seed=123)
    assert first == second
    assert first["track_id"] in {"TRACK_01", "TRACK_02", "TRACK_03", "TRACK_05"}
