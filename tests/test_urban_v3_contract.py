from __future__ import annotations

import json
import math

import numpy as np
import pytest

from autonomous_rl.environment.urban_entities import StaticObstacle
from autonomous_rl.environment.urban_environment import (
    URBAN_DQN_ACTIONS,
    URBAN_OBSERVATION_VERSION,
    UrbanDrivingEnv,
)


def clean_env(algorithm="ppo", seed=810):
    env = UrbanDrivingEnv(
        algorithm=algorithm, seed=seed, num_vehicles=1, num_pedestrians=0, num_obstacles=0,
    )
    env.traffic_vehicles = []
    env.pedestrians = []
    env.static_obstacles = []
    env._nearest_light = lambda *_args, **_kwargs: (None, None)
    return env


def test_v3_contract_and_continuous_symmetric_action_bounds():
    assert URBAN_OBSERVATION_VERSION == "urban_v3"
    for algorithm in ("ppo", "sac", "ddpg"):
        env = clean_env(algorithm)
        assert env.action_space.low.tolist() == [-1.0, -1.0]
        assert env.action_space.high.tolist() == [1.0, 1.0]
        env.close()


@pytest.mark.parametrize("algorithm,expected_squash", (("ppo", False), ("sac", True), ("ddpg", True)))
def test_sb3_continuous_scaling_preserves_v3_normalized_actions(algorithm, expected_squash):
    from autonomous_rl.agents.registry import build_model

    env = clean_env(algorithm, seed=824)
    model = build_model(algorithm, env, seed=824, device="cpu")
    assert bool(model.policy.squash_output) is expected_squash
    normalized = np.asarray([[-1.0, -0.5], [0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    scaled = model.policy.scale_action(normalized)
    restored = model.policy.unscale_action(scaled)
    assert scaled == pytest.approx(normalized)
    assert restored == pytest.approx(normalized)
    env.close()


@pytest.mark.parametrize("steering", (-1.0, 0.0, 1.0))
@pytest.mark.parametrize("longitudinal", (-1.0, 0.0, 1.0))
def test_manual_action_grid_maps_to_controls_and_speed(steering, longitudinal):
    env = clean_env(seed=811)
    env.ego_vehicle.reset(env.ego_vehicle.x, env.ego_vehicle.y, env.ego_vehicle.heading, velocity=0.0)
    expected = UrbanDrivingEnv._decode_throttle(longitudinal)
    observed_steering, throttle, brake = env._ego_control(np.asarray([steering, longitudinal], dtype=np.float32))
    assert observed_steering == steering
    assert (throttle, brake) == expected
    initial_speed = env.ego_vehicle.velocity
    for _ in range(5):
        if not env.episode_done:
            _, _, terminated, truncated, _ = env.step(np.asarray([steering, longitudinal], dtype=np.float32))
            assert not (terminated or truncated)
    if longitudinal > 0:
        assert env.ego_vehicle.velocity > initial_speed
    if longitudinal == 0:
        assert env.ego_vehicle.velocity == initial_speed
    env.close()


def test_dqn_all_42_actions_have_documented_steering_and_longitudinal_semantics():
    assert len(URBAN_DQN_ACTIONS) == 42
    env = clean_env("dqn")
    env._obstacle_avoidance = lambda steering: (steering, False)
    commands = []
    steering_values = []
    for action_index, (steering, command) in enumerate(URBAN_DQN_ACTIONS):
        actual_steering, throttle, brake = env._ego_control(action_index)
        steering_values.append(actual_steering)
        commands.append(command)
        if command == 0.0:
            assert throttle == 0.0 and brake == 1.0
        elif command == 0.1:
            assert throttle == 0.0 and brake == pytest.approx(0.5)
        elif command == 0.2:
            assert throttle == 0.0 and brake == 0.0
        else:
            assert throttle > 0.0 and brake == 0.0
    assert steering_values[:6] == pytest.approx([-1.0] * 6)
    assert commands[:6] == [0.0, 0.1, 0.2, 0.45, 0.7, 1.0]
    env.close()


def test_safety_brakes_for_path_blocker_but_not_laterally_clear_object():
    env = clean_env(seed=812)
    x, y, heading = env.ego_vehicle.x, env.ego_vehicle.y, env.ego_vehicle.heading
    forward = np.asarray([math.cos(heading), math.sin(heading)])
    left = np.asarray([-forward[1], forward[0]])
    env.static_obstacles = [StaticObstacle("ahead", "barrier", *(np.asarray([x, y]) + forward * 4.0), 0.5)]
    _, throttle, brake = env._ego_control(np.asarray([0.0, 1.0], dtype=np.float32))
    assert throttle == 0.0 and brake == 1.0
    assert env.last_safety_overrides == ("obstacle_steering", "obstacle_braking")
    env.static_obstacles = [StaticObstacle("clear", "barrier", *(np.asarray([x, y]) + forward * 3.4 + left * 2.4), 0.5)]
    _, _, brake = env._ego_control(np.asarray([0.0, 1.0], dtype=np.float32))
    assert brake == 0.0
    assert "obstacle_braking" not in env.last_safety_overrides
    env.close()


def test_safety_no_obstacle_and_signal_states():
    env = clean_env(seed=813)
    _, throttle, brake = env._ego_control(np.asarray([0.0, 1.0], dtype=np.float32))
    assert throttle == 1.0 and brake == 0.0
    assert env.last_safety_overrides == ()

    class Light:
        def __init__(self, state):
            self.state = state
        def state_for_heading(self, _heading):
            return self.state

    env._nearest_light = lambda *_args, **_kwargs: (Light("red"), 5.0)
    _, throttle, brake = env._ego_control(np.asarray([0.0, 1.0], dtype=np.float32))
    assert throttle == 0.0 and brake == 1.0
    assert env.last_safety_overrides == ("traffic_signal_braking",)
    env._nearest_light = lambda *_args, **_kwargs: (Light("green"), 5.0)
    _, throttle, brake = env._ego_control(np.asarray([0.0, 1.0], dtype=np.float32))
    assert throttle == 1.0 and brake == 0.0
    env._nearest_light = lambda *_args, **_kwargs: (None, None)
    _, throttle, brake = env._ego_control(np.asarray([0.0, 1.0], dtype=np.float32))
    assert throttle == 1.0 and brake == 0.0
    env.close()


def test_safety_reason_and_requested_vs_final_controls_are_reported():
    env = clean_env(seed=814)
    position = np.asarray([env.ego_vehicle.x, env.ego_vehicle.y])
    forward = np.asarray([math.cos(env.ego_vehicle.heading), math.sin(env.ego_vehicle.heading)])
    env.static_obstacles = [StaticObstacle("ahead", "barrier", *(position + forward * 4.0), 0.5)]
    _, _, _, _, info = env.step(np.asarray([0.0, 1.0], dtype=np.float32))
    assert info["original_action"] == (0.0, 1.0)
    assert info["raw_policy_action"] == (0.0, 1.0)
    assert info["safety_override_reason"] == "obstacle_steering,obstacle_braking"
    assert info["final_controls"][2] == 1.0
    env.close()


def test_stationary_route_progress_is_constant_and_costs_small_time_penalty():
    env = clean_env(seed=815)
    env.ego_vehicle.reset(env.ego_vehicle.x, env.ego_vehicle.y, env.ego_vehicle.heading, velocity=0.0)
    initial = env._previous_route_progress
    progresses = []
    for _ in range(4):
        _, _, _, _, info = env.step(np.asarray([0.0, 0.0], dtype=np.float32))
        progresses.append(info["route_progress"])
    assert progresses == pytest.approx([initial] * 4)
    assert info["reward_components"]["no_progress_time_cost"] == -0.02
    assert info["reward_components"]["route_progress"] == 0.0
    env.close()


def test_destination_proximity_does_not_disable_safe_speed_reward_before_goal():
    env = clean_env(seed=816)
    route = env.ego_route
    endpoint = np.asarray(route.points[-1], dtype=float)
    direction = endpoint - np.asarray(route.points[-2], dtype=float)
    direction /= np.linalg.norm(direction)
    position = endpoint - direction * 10.0
    env.ego_vehicle.reset(position[0], position[1], math.atan2(direction[1], direction[0]), velocity=2.0)
    _, progress, _ = env._route_position(route, position, 0.0)
    env._previous_route_progress = progress
    _, _, terminated, truncated, info = env.step(np.asarray([0.0, 0.5], dtype=np.float32))
    assert info["destination_distance"] < 18.0
    assert not (terminated or truncated)
    assert info["reward_components"]["safe_speed"] > 0.0
    assert info["reward_components"]["unnecessary_braking"] == 0.0
    env.close()


def test_route_start_heading_destination_bearing_maneuver_and_progress_are_consistent():
    env = clean_env(seed=202)
    route = env.ego_route
    start = np.asarray(route.points[0])
    first_segment = np.asarray(route.points[1]) - start
    expected_heading = math.atan2(first_segment[1], first_segment[0])
    assert env.ego_start == route.nodes[0]
    assert env.ego_goal == route.nodes[-1]
    assert np.asarray([env.ego_vehicle.x, env.ego_vehicle.y]) == pytest.approx(start)
    assert env.ego_vehicle.heading == pytest.approx(expected_heading)
    observation = env._get_observation()
    assert observation[34] == pytest.approx(0.0, abs=1e-6)
    assert observation[35] == pytest.approx(0.0, abs=1e-6)
    assert observation[36] == pytest.approx(0.0)
    destination = np.asarray(route.points[-1])
    expected_bearing = env._wrap_angle(math.atan2(*(destination - start)[::-1]) - expected_heading)
    assert observation[38] == pytest.approx(expected_bearing / math.pi)
    maneuver_angle, maneuver_distance = env._next_maneuver_features(0.0)
    assert observation[39] == pytest.approx(maneuver_angle / math.pi)
    assert observation[40] == pytest.approx(min(maneuver_distance / 60.0, 1.0))
    env.close()


def test_reward_prefers_progress_and_penalizes_only_unnecessary_braking():
    rewards = []
    for seed, longitudinal in ((816, 0.25), (817, 0.6), (818, 1.0)):
        env = clean_env(seed=seed)
        env.ego_vehicle.reset(env.ego_vehicle.x, env.ego_vehicle.y, env.ego_vehicle.heading, velocity=0.0)
        _, reward, _, _, info = env.step(np.asarray([0.0, longitudinal], dtype=np.float32))
        rewards.append((info["reward_components"]["route_progress"], reward))
        env.close()
    assert rewards[0][0] < rewards[1][0] < rewards[2][0]
    assert rewards[0][1] < rewards[1][1] < rewards[2][1]

    env = clean_env(seed=819)
    env.ego_vehicle.reset(env.ego_vehicle.x, env.ego_vehicle.y, env.ego_vehicle.heading, velocity=2.0)
    _, braking_reward, _, _, info = env.step(np.asarray([0.0, -0.5], dtype=np.float32))
    assert info["reward_components"]["unnecessary_braking"] == pytest.approx(-0.01)
    assert info["safety_override_reason"] == "none"
    env.close()
    env = clean_env(seed=819)
    env.ego_vehicle.reset(env.ego_vehicle.x, env.ego_vehicle.y, env.ego_vehicle.heading, velocity=2.0)
    _, neutral_reward, _, _, _ = env.step(np.asarray([0.0, 0.0], dtype=np.float32))
    assert neutral_reward > braking_reward
    env.close()


def test_collision_offroad_and_destination_rewards_keep_terminal_ordering():
    collision_env = clean_env(seed=820)
    pos = np.asarray([collision_env.ego_vehicle.x, collision_env.ego_vehicle.y])
    collision_env.ego_vehicle.reset(*pos, collision_env.ego_vehicle.heading, velocity=0.0)
    collision_env.static_obstacles = [StaticObstacle("contact", "barrier", *pos, 0.5)]
    _, collision_reward, terminated, _, collision_info = collision_env.step(np.asarray([0.0, 0.0], dtype=np.float32))
    assert terminated and collision_info["reward_components"]["collision"] == -100.0
    collision_env.close()

    offroad_env = clean_env(seed=821)
    offroad_env.ego_vehicle.reset(-100.0, -100.0, offroad_env.ego_vehicle.heading, velocity=0.0)
    _, offroad_reward, terminated, _, offroad_info = offroad_env.step(np.asarray([0.0, 0.0], dtype=np.float32))
    assert terminated and offroad_info["reward_components"]["offroad"] == -50.0
    offroad_env.close()

    success_env = clean_env(seed=822)
    end = success_env.ego_route.points[-1]
    tangent = success_env.ego_route.points[-1] - success_env.ego_route.points[-2]
    tangent /= np.linalg.norm(tangent)
    success_env.ego_vehicle.reset(*(end - tangent), math.atan2(tangent[1], tangent[0]), velocity=0.3)
    success_env._previous_route_progress = 0.98
    _, success_reward, terminated, _, success_info = success_env.step(np.asarray([0.0, 0.0], dtype=np.float32))
    assert terminated and success_info["route_complete"]
    assert success_info["reward_components"]["destination_success"] == 100.0
    assert success_reward > collision_reward and success_reward > offroad_reward
    success_env.close()


def test_new_loader_rejects_v2_metadata_without_loading_weights(tmp_path):
    from autonomous_rl.inference import load_for_inference
    from stable_baselines3 import PPO

    checkpoint_dir = tmp_path / "ppo" / "seed_101"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "model_final.zip"
    checkpoint.write_bytes(b"not loaded")
    (checkpoint_dir / "training_config.json").write_text(json.dumps({
        "algorithm": "ppo", "seed": 101, "observation_contract_version": "urban_v2",
        "action_contract": "continuous_steer_longitudinal_v2",
    }), encoding="utf-8")
    env = clean_env(seed=823)
    with pytest.raises(ValueError, match="urban_v2 checkpoints are incompatible"):
        load_for_inference(PPO, checkpoint, env, device="cpu", seed=101)
    env.close()


@pytest.mark.parametrize("algorithm", ("dqn", "ppo", "sac", "ddpg"))
def test_v3_checkpoint_save_load_and_inference_without_learning(tmp_path, algorithm):
    from stable_baselines3 import DDPG, DQN, PPO, SAC

    from autonomous_rl.agents.registry import build_model
    from autonomous_rl.environment.urban_environment import (
        URBAN_ACTION_CONTRACT_VERSION, URBAN_CONTINUOUS_ACTION_CONTRACT,
        URBAN_DQN_ACTION_CONTRACT,
    )
    from autonomous_rl.inference import load_for_inference

    model_classes = {"dqn": DQN, "ppo": PPO, "sac": SAC, "ddpg": DDPG}
    run = tmp_path / algorithm / "seed_101"
    run.mkdir(parents=True)
    env = clean_env(algorithm, seed=101)
    model = build_model(algorithm, env, seed=101, device="cpu")
    model.save(str(run / "model"))
    (run / "training_config.json").write_text(json.dumps({
        "algorithm": algorithm,
        "seed": 101,
        "observation_contract_version": URBAN_OBSERVATION_VERSION,
        "environment_contract_version": URBAN_OBSERVATION_VERSION,
        "action_contract_version": URBAN_ACTION_CONTRACT_VERSION,
        "action_contract": URBAN_DQN_ACTION_CONTRACT if algorithm == "dqn" else URBAN_CONTINUOUS_ACTION_CONTRACT,
    }), encoding="utf-8")
    loaded, load_mode = load_for_inference(model_classes[algorithm], run / "model.zip", env, device="cpu", seed=101)
    action, _ = loaded.predict(env._get_observation(), deterministic=True)
    if algorithm == "dqn":
        assert env.action_space.contains(int(np.asarray(action).item()))
    else:
        assert env.action_space.contains(np.asarray(action, dtype=np.float32))
    assert load_mode == "full_checkpoint"
    assert env.episode_steps == 0
    env.close()


def test_demo_checkpoint_discovery_skips_urban_v2_and_finds_v3(tmp_path):
    from scripts.urban_visual_demo import find_urban_checkpoint

    old_dir = tmp_path / "urban_old" / "dqn" / "seed_101"
    old_dir.mkdir(parents=True)
    (old_dir / "training_config.json").write_text(json.dumps({
        "algorithm": "dqn", "seed": 101, "observation_contract_version": "urban_v2",
    }), encoding="utf-8")
    (old_dir / "model_best.zip").write_bytes(b"v2")
    assert find_urban_checkpoint(tmp_path, "dqn", 101) is None

    new_dir = tmp_path / "urban_new" / "dqn" / "seed_101"
    new_dir.mkdir(parents=True)
    (new_dir / "training_config.json").write_text(json.dumps({
        "algorithm": "dqn", "seed": 101, "observation_contract_version": "urban_v3",
            "environment_contract_version": "urban_v3", "action_contract": "urban_dqn_v3",
            "action_contract_version": "urban_actions_v3",
    }), encoding="utf-8")
    checkpoint = new_dir / "model_best.zip"
    checkpoint.write_bytes(b"v3")
    assert find_urban_checkpoint(tmp_path, "dqn", 101) == checkpoint
