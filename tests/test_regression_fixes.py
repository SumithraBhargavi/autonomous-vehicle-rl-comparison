import math
import numpy as np
import pytest

from autonomous_rl.config import RewardConfig, SCENARIO_LIBRARY, TrainingConfig
from autonomous_rl.environment.driving_env import DrivingEnv, DQNDrivingEnv, make_env
from autonomous_rl.environment.lidar import LidarSensor
from autonomous_rl.environment.reward import compute_reward
from autonomous_rl.environment.track import Track, TrackConfig
from autonomous_rl.environment.vehicle import Vehicle, VehicleConfig


def test_scenario_selection_deterministic_across_resets():
    """Verify that when a scenario is selected from SCENARIO_LIBRARY, its parameters remain fixed across resets."""
    cfg = TrainingConfig()
    cfg.scenario_name = "NOISE_25"
    env = DrivingEnv(config=cfg, seed=42)

    for step_seed in [101, 202, 303]:
        env.reset(seed=step_seed)
        assert env.scenario["scenario_name"] == "NOISE_25"
        assert env.config.sensor_degradation.gaussian_noise == 0.25
        assert env.config.sensor_degradation.beam_dropout == 0.0
        assert env.track.track_id == "TRACK_02"
        assert env.config.traffic.density == "low"
    env.close()


def test_lap_completion_forward_wraparound():
    """Verify that advancing from progress > 0.85 to progress < 0.15 registers a lap completion."""
    env = DrivingEnv(seed=123)
    env.reset(seed=123)

    # Set vehicle state near finish line
    env.prev_progress = 0.98
    # Mock vehicle position just past the finish line (progress ~ 0.01)
    pt = env.track.sample_point(0.01)
    env.vehicle.reset(float(pt[0]), float(pt[1]), float(env.vehicle.heading), velocity=2.5)

    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
    assert info["lap_complete"] is True
    assert env.prev_progress < 0.15
    env.close()


def test_reward_wraparound_positive_gain():
    """Verify that crossing finish line produces a positive progress reward instead of large negative drop."""
    cfg = RewardConfig()
    veh_cfg = VehicleConfig(velocity=5.0)
    track = Track.from_config(TrackConfig(track_id="TRACK_02"))
    dummy_veh = Vehicle(veh_cfg, 0.0, 0.0, 0.0)

    # Normal forward step: 0.98 to 0.01 (wrap-around)
    rew, components = compute_reward(
        vehicle_state=dummy_veh.state,
        track=track,
        prev_progress=0.98,
        current_progress=0.01,
        cross_track_error=0.0,
        collision=False,
        off_track=False,
        lap_completed=True,
        config=cfg,
        return_components=True,
    )
    # Wrap-around delta is (0.01 + 1.0 - 0.98) = 0.03 -> progress_reward = 2.0 * 3.0 = +6.0
    assert components["progress_reward"] > 0.0
    assert rew > cfg.lap_bonus  # Total reward should be > lap bonus (40.0)


def test_analytical_obstacle_intersection_in_lidar():
    """Verify analytical ray-circle intersection in LidarSensor detects obstacle with exact geometric accuracy."""
    track = Track.from_config(TrackConfig(track_id="TRACK_02", width=30.0))
    from autonomous_rl.config import LidarConfig
    lidar_cfg = LidarConfig(num_beams=3, field_of_view=np.deg2rad(10), max_range=30.0)
    sensor = LidarSensor(lidar_cfg, track)

    # Place vehicle on track centerline
    pt = track.sample_point(0.1)
    tangent = track.sample_tangent(0.1)
    heading = math.atan2(tangent[1], tangent[0])

    # Obstacle 10m ahead along tangent with radius=1.0 (eff_radius = 1.5)
    ox = float(pt[0] + 10.0 * math.cos(heading))
    oy = float(pt[1] + 10.0 * math.sin(heading))
    readings = sensor.scan(float(pt[0]), float(pt[1]), heading, obstacles=[(ox, oy, 1.0)])
    center_beam = readings[1]
    expected_dist = (10.0 - 1.5) / 30.0
    assert abs(center_beam - expected_dist) < 0.02


def test_experiment_contract_spaces_preserved():
    """Verify that observation and action spaces strictly adhere to FINAL_EXPERIMENT_CONTRACT.md."""
    continuous_env = make_env(algorithm="ppo")
    assert continuous_env.observation_space.shape == (37,)
    assert continuous_env.observation_space.dtype == np.float32
    assert continuous_env.observation_space.low[0] == 0.0
    assert continuous_env.observation_space.high[0] == 1.0

    assert continuous_env.action_space.shape == (2,)
    assert continuous_env.action_space.low[0] == -1.0
    assert continuous_env.action_space.high[0] == 1.0
    assert continuous_env.action_space.low[1] == 0.0
    assert continuous_env.action_space.high[1] == 1.0

    dqn_env = make_env(algorithm="dqn")
    assert dqn_env.observation_space.shape == (37,)
    assert dqn_env.action_space.n == 35  # 7 steering bins * 5 throttle bins
    continuous_env.close()
    dqn_env.close()
