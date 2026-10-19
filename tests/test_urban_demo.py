from __future__ import annotations

import math
from pathlib import Path
import tkinter as tk

import numpy as np
import pytest

from autonomous_rl.environment.urban_entities import Pedestrian, StaticObstacle, TrafficLight
from autonomous_rl.environment.urban_environment import UrbanDrivingEnv
from autonomous_rl.environment.urban_map import available_maps
from autonomous_rl.environment.urban_renderer import UrbanRenderer
from autonomous_rl.environment.route_planner import reachable_nodes, shortest_route


@pytest.mark.parametrize("map_id", list(available_maps()))
def test_urban_maps_have_valid_connected_routes(map_id):
    urban_map = available_maps()[map_id]
    assert len(reachable_nodes(urban_map, next(iter(urban_map.nodes)))) == len(urban_map.nodes)
    for road in urban_map.roads:
        assert road.start in urban_map.nodes
        assert road.end in urban_map.nodes
        assert len(road.points) >= 2
        assert road.width > 0
    route = shortest_route(urban_map, urban_map.destinations[0], urban_map.destinations[-1])
    assert len(route.points) >= 2
    assert route.length > 0


def test_roundabout_direction_is_respected():
    urban_map = available_maps()["small_city_block"]
    route = shortest_route(urban_map, "circle_n", "circle_e")
    assert route.nodes[:2] == ("circle_n", "circle_e")
    assert route.roads[0].one_way


def test_urban_policy_spaces_and_step_match_saved_agents():
    for algorithm in ("dqn", "ppo", "sac", "ddpg"):
        env = UrbanDrivingEnv(algorithm=algorithm, seed=21, num_vehicles=3, num_pedestrians=2)
        observation, _ = env.reset(seed=21)
        assert observation.shape == (50,)
        assert env.observation_space.contains(observation)
        action = 17 if algorithm == "dqn" else np.array([0.0, 0.2], dtype=np.float32)
        next_observation, _, _, _, info = env.step(action)
        assert next_observation.shape == (50,)
        assert np.isfinite(next_observation).all()
        assert info["map_id"] == env.map_id
        env.close()


def test_urban_observation_contract_includes_navigation_signal_and_pedestrian_state():
    env = UrbanDrivingEnv(algorithm="ppo", seed=121, num_vehicles=1, num_pedestrians=1)
    observation, _ = env.reset(seed=121)
    assert observation.shape == (50,)
    assert env.observation_space.shape == (50,)
    assert env.observation_space.contains(observation)
    assert np.isfinite(observation).all()
    # 37 legacy-width features followed by destination, maneuver, signal, and pedestrian state.
    assert 0.0 <= observation[37] <= 1.0
    assert -1.0 <= observation[38] <= 1.0
    assert -1.0 <= observation[39] <= 1.0
    assert 0.0 <= observation[40] <= 1.0
    assert np.isclose(observation[41:45].sum(), 1.0)
    assert -1.0 <= observation[47] <= 1.0
    assert -1.0 <= observation[48] <= 1.0
    assert observation[49] == 1.0
    env.pedestrians = []
    observation = env._get_observation()
    assert observation[49] == 0.0
    assert observation[46] == 1.0
    assert env.observation_space.contains(observation)
    env.close()


def test_urban_dqn_action_set_has_braking_and_preserves_legacy_action_contract():
    urban = UrbanDrivingEnv(algorithm="dqn", seed=122, num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    assert urban.action_space.n == 42
    urban._obstacle_avoidance = lambda steering: (steering, False)
    urban._nearest_light = lambda *_args, **_kwargs: (None, None)
    urban._all_obstacles = lambda: []
    steering_bin = 3
    controls = [urban._ego_control(steering_bin * 6 + index) for index in range(6)]
    assert controls[0] == (0.0, 0.0, 1.0)
    assert controls[1] == (0.0, 0.0, 0.5)
    assert controls[2] == (0.0, 0.0, 0.0)
    assert controls[3][1] > 0.0 and controls[3][2] == 0.0
    assert controls[-1][1] == 1.0 and controls[-1][2] == 0.0
    legacy = UrbanDrivingEnv(algorithm="dqn", seed=122, legacy_policy_compatibility=True)
    assert legacy.action_space.n == 35
    legacy.close()
    urban.close()


def test_reward_suppresses_speed_incentive_while_safety_controller_brakes():
    env = UrbanDrivingEnv(algorithm="ppo", seed=123, num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    env.traffic_vehicles = []
    env.pedestrians = []
    def controlled_step(_action):
        env.last_safety_overrides = ("obstacle_braking",)
        env.last_policy_action = (0.0, 1.0)
        env.last_applied_controls = (0.0, 0.0, 1.0)
        return 0.0, 0.0, 1.0
    env._ego_control = controlled_step
    _, _, terminated, _, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
    assert not terminated
    assert info["reward_components"]["safe_speed"] == 0.0
    assert info["safety_overrides"] == ("obstacle_braking",)
    assert info["safety_override_counts"]["obstacle_braking"] == 1
    assert info["policy_action"] == (0.0, 1.0)
    assert info["applied_controls"] == (0.0, 0.0, 1.0)
    env.close()


def test_red_light_violation_is_counted_once_per_signal():
    env = UrbanDrivingEnv(algorithm="ppo", seed=124, num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    env.traffic_vehicles = []
    env.pedestrians = []
    signal = TrafficLight("test_signal", 0.0, 0.0)
    signal.elapsed = 0.0  # horizontal approach is red in the initial phase
    env.traffic_lights = {"test_signal": signal}
    previous, current = np.array([-3.0, 0.0]), np.array([0.0, 0.0])
    assert env._red_light_crossed(previous, current, 0.0)
    assert not env._red_light_crossed(previous, current, 0.0)
    env._violated_signal_ids.clear()
    env.static_obstacles = []
    # The synthetic signal is at the map origin, outside this map's road union.
    # Keep this test focused on violation accounting and braking behavior.
    actual_edge_clearance = env.road_network.edge_clearance
    env.road_network.edge_clearance = lambda _position: 0.0
    env.ego_vehicle.reset(signal.x - 2.6, signal.y, 0.0, velocity=8.0)
    _, _, terminated, truncated, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
    assert not terminated and not truncated
    assert info["traffic_light_violation"] is True
    assert info["traffic_light_violation_count"] == 1
    assert info["safety_overrides"] == ("traffic_signal_braking",)
    assert info["safety_override_counts"]["traffic_signal_braking"] == 1
    assert info["reward_components"]["red_light_violation"] == -25.0
    # E is a perpendicular junction where two road corridors meet.
    assert actual_edge_clearance(np.array([-48.0, 0.0])) <= 0.0
    assert actual_edge_clearance(np.array([1000.0, 1000.0])) > 1.0
    env.close()


def test_gui_close_is_idempotent_and_new_run_checkpoint_discovery_is_contract_checked(tmp_path):
    import json
    from scripts.urban_visual_demo import UrbanSimulationApp, find_urban_checkpoint

    class Root:
        def __init__(self):
            self.destroy_count = 0
        def destroy(self):
            self.destroy_count += 1

    class Environment:
        def __init__(self):
            self.close_count = 0
        def close(self):
            self.close_count += 1

    app = UrbanSimulationApp.__new__(UrbanSimulationApp)
    app.root = Root()
    app.environment = Environment()
    app.closed = False
    app._after_id = None
    app.close()
    app.close()
    assert app.environment.close_count == 1
    assert app.root.destroy_count == 1

    run_root = tmp_path / "urban_20261002T120000Z"
    checkpoint_dir = run_root / "dqn" / "seed_101"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "training_config.json").write_text(json.dumps({
        "algorithm": "dqn", "seed": 101, "observation_contract_version": "urban_v3",
        "environment_contract_version": "urban_v3", "action_contract_version": "urban_actions_v3",
        "action_contract": "urban_dqn_v3",
    }), encoding="utf-8")
    checkpoint = checkpoint_dir / "model_best.zip"
    checkpoint.write_bytes(b"test placeholder")
    assert find_urban_checkpoint(tmp_path, "dqn", 101) == checkpoint
    assert find_urban_checkpoint(tmp_path, "ppo", 101) is None


def test_fixed_seed_reproduces_route_traffic_and_pedestrians():
    first = UrbanDrivingEnv(seed=44, num_vehicles=5, num_pedestrians=4)
    second = UrbanDrivingEnv(seed=44, num_vehicles=5, num_pedestrians=4)
    first_observation, first_info = first.reset(seed=44)
    second_observation, second_info = second.reset(seed=44)
    assert np.array_equal(first_observation, second_observation)
    assert first_info["route"] == second_info["route"]
    assert [(npc.vehicle.x, npc.vehicle.y) for npc in first.traffic_vehicles] == [
        (npc.vehicle.x, npc.vehicle.y) for npc in second.traffic_vehicles
    ]
    assert [tuple(ped.position) for ped in first.pedestrians] == [tuple(ped.position) for ped in second.pedestrians]
    first.close()
    second.close()


def test_pedestrian_waits_for_signal_and_moves_on_walk():
    signal = TrafficLight("crossing", 0.0, 0.0)
    pedestrian = Pedestrian(1, "test", np.array([-2.0, 0.0]), np.array([-2.0, 0.0]), np.array([2.0, 0.0]), 1.0, 0.0)
    original = pedestrian.position.copy()
    pedestrian.step(0.1, signal.walk_allowed)
    assert np.array_equal(pedestrian.position, original)
    signal.elapsed = signal.green_duration + signal.yellow_duration
    assert signal.walk_allowed
    pedestrian.step(0.1, signal.walk_allowed)
    assert not np.array_equal(pedestrian.position, original)


def test_vehicle_and_static_obstacle_collision_detection():
    env = UrbanDrivingEnv(seed=4, num_vehicles=3, num_pedestrians=0)
    env.traffic_vehicles = []
    obstacle = env.static_obstacles[0]
    env.ego_vehicle.reset(obstacle.x, obstacle.y, 0.0)
    collision, pedestrian_collision, _ = env._collisions()
    assert collision and not pedestrian_collision

    env.static_obstacles = []
    env.traffic_vehicles = [env._make_npc(0, env.urban_map.destinations[0], env.urban_map.destinations[-1])]
    env.traffic_vehicles[0].vehicle.reset(env.ego_vehicle.x, env.ego_vehicle.y, 0.0)
    collision, pedestrian_collision, _ = env._collisions()
    assert collision and not pedestrian_collision
    env.close()


@pytest.mark.parametrize("object_kind", ("vehicle", "static_obstacle", "pedestrian"))
def test_collision_terminates_once_without_resetting_route_or_position(object_kind, monkeypatch):
    env = UrbanDrivingEnv(
        seed=47,
        num_vehicles=3 if object_kind == "vehicle" else 1,
        num_pedestrians=1 if object_kind == "pedestrian" else 0,
    )
    env.static_obstacles = []
    start_position = np.array([env.ego_vehicle.x, env.ego_vehicle.y])
    original_route = env.ego_route.nodes
    monkeypatch.setattr(env, "_ego_control", lambda _action: (0.0, 0.0, 1.0))
    if object_kind == "vehicle":
        npc = env.traffic_vehicles[0]
        npc.vehicle.reset(float(start_position[0]), float(start_position[1]), 0.0, velocity=0.0)
        monkeypatch.setattr(env, "_npc_step", lambda _npc: None)
    elif object_kind == "static_obstacle":
        env.static_obstacles = [StaticObstacle("impact", "barrier", float(start_position[0]), float(start_position[1]), 0.5)]
    else:
        pedestrian = env.pedestrians[0]
        pedestrian.position = start_position.copy()
        monkeypatch.setattr(pedestrian, "step", lambda *_args: None)

    _, _, terminated, truncated, info = env.step(0)

    assert terminated and not truncated
    assert info["collision"] is True
    assert info["pedestrian_collision"] is (object_kind == "pedestrian")
    assert info["collision_count"] == env.collision_count == 1
    assert info["route"] == original_route
    assert np.linalg.norm(np.array([env.ego_vehicle.x, env.ego_vehicle.y]) - start_position) < 1.0
    with pytest.raises(RuntimeError, match="call reset"):
        env.step(0)
    assert env.collision_count == 1
    env.close()


def test_pedestrian_collision_and_safety_distance():
    env = UrbanDrivingEnv(seed=6, num_vehicles=1, num_pedestrians=1)
    env.traffic_vehicles = []
    env.static_obstacles = []
    pedestrian = env.pedestrians[0]
    pedestrian.position = np.array([env.ego_vehicle.x + 0.5, env.ego_vehicle.y])
    collision, pedestrian_collision, _ = env._collisions()
    assert collision and pedestrian_collision
    pedestrian.position = np.array([env.ego_vehicle.x + 2.0, env.ego_vehicle.y])
    collision, pedestrian_collision, safety_events = env._collisions()
    assert not collision and not pedestrian_collision and safety_events == 1
    env.close()


def test_traffic_signal_phase_and_heading_rules():
    signal = TrafficLight("junction", 0.0, 0.0)
    assert signal.state_for_heading(0.0) == "red"
    assert signal.state_for_heading(math.pi / 2) == "green"
    signal.step(signal.green_duration + 0.1)
    assert signal.color == "yellow"
    signal.step(signal.yellow_duration + 0.1)
    assert signal.walk_allowed


def test_render_state_contains_all_demo_layers():
    env = UrbanDrivingEnv(seed=9, num_vehicles=3, num_pedestrians=2)
    frame_state = env.render()
    assert set(frame_state) == {"map", "ego", "traffic", "pedestrians", "obstacles", "signals", "lidar", "route", "info"}
    assert frame_state["ego"] is env.ego_vehicle
    assert len(frame_state["traffic"]) == 2
    assert len(frame_state["pedestrians"]) == 2
    env.close()


def test_renderer_marks_collision_and_displays_collision_count():
    class FakeCanvas:
        def __init__(self):
            self.text = []
            self.width = 900
            self.height = 600

        def winfo_width(self):
            return self.width

        def winfo_height(self):
            return self.height

        def configure(self, **_kwargs):
            pass

        def delete(self, *_args):
            pass

        def __getattr__(self, name):
            if name.startswith("create_"):
                def create(*args, **_kwargs):
                    if name == "create_text":
                        self.text.append(args[2] if len(args) > 2 else _kwargs.get("text", ""))
                    return len(self.text)
                return create
            raise AttributeError(name)

    env = UrbanDrivingEnv(seed=48, num_vehicles=1, num_pedestrians=0)
    env.collision_count = 2
    env.current_info = {"collision": True, "avoiding": "pedestrian"}
    canvas = FakeCanvas()
    UrbanRenderer(canvas, env).draw()
    assert "COLLISIONS: 2" in canvas.text
    assert "COLLISION — EPISODE TERMINATED" in canvas.text
    assert "PASSING PEDESTRIAN" in canvas.text
    env.close()


@pytest.mark.parametrize("algorithm", ("dqn", "ppo", "sac", "ddpg"))
def test_completed_seed_101_checkpoint_loads_and_predicts(algorithm):
    from stable_baselines3 import DDPG, DQN, PPO, SAC
    from autonomous_rl.inference import load_for_inference

    model_classes = {"dqn": DQN, "ppo": PPO, "sac": SAC, "ddpg": DDPG}
    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "models" / "benchmark_gpu" / algorithm / "seed_101" / "model_final.zip"
    if not checkpoint.is_file():
        pytest.skip(f"Completed benchmark checkpoint is not present: {checkpoint}")
    env = UrbanDrivingEnv(
        algorithm=algorithm, seed=101, num_vehicles=1, num_pedestrians=0,
        legacy_policy_compatibility=True,
    )
    model, load_mode = load_for_inference(model_classes[algorithm], checkpoint, env, device="cpu", seed=101)
    assert load_mode in ("full_checkpoint", "policy_weights_only_optimizer_incompatible")
    observation, _ = env.reset(seed=101)
    action, _ = model.predict(observation, deterministic=True)
    if algorithm == "dqn":
        assert env.action_space.contains(int(np.asarray(action).item()))
    else:
        assert env.action_space.contains(np.asarray(action, dtype=np.float32))
    env.close()


def test_lidar_returns_the_position_of_a_real_static_obstacle():
    env = UrbanDrivingEnv(seed=18, num_vehicles=1, num_pedestrians=0)
    env.ego_vehicle.reset(-40.0, 0.0, 0.0, velocity=0.0)
    env.static_obstacles = [StaticObstacle("test_car", "parked_car", -32.0, 0.0, 1.0)]
    observation = env._get_observation()
    assert observation.shape == (50,)
    hits = [hit for hit in env.last_lidar_detections if hit["object_id"] == "test_car"]
    assert hits
    assert 0.0 < hits[0]["distance"] < 10.0
    assert len(env.last_lidar_detections) == 32
    env.close()


def test_rule_based_ego_controller_follows_route_and_obstacle_count_is_configurable():
    env = UrbanDrivingEnv(seed=25, algorithm="rule_based", num_vehicles=1, num_pedestrians=0, num_obstacles=1)
    assert len(env.static_obstacles) == 1
    start_progress = env._route_position(env.ego_route, np.array([env.ego_vehicle.x, env.ego_vehicle.y]))[1]
    for _ in range(20):
        action = env.rule_based_action()
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    end_progress = env._route_position(env.ego_route, np.array([env.ego_vehicle.x, env.ego_vehicle.y]))[1]
    assert end_progress > start_progress
    env.close()


def test_rule_based_controller_dodges_a_clear_static_obstacle_and_keeps_route():
    env = UrbanDrivingEnv(seed=25, algorithm="rule_based", num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    env.static_obstacles = []
    start = np.array([env.ego_vehicle.x, env.ego_vehicle.y])
    direction = np.array([math.cos(env.ego_vehicle.heading), math.sin(env.ego_vehicle.heading)])
    obstacle_position = start + direction * 9.0
    env.static_obstacles = [StaticObstacle("avoidance_test", "barrier", *obstacle_position, 0.5)]
    route = env.ego_route.nodes
    steering, _, brake = env._ego_control(env.rule_based_action())
    assert abs(steering) > 0.5
    assert brake == 0.0

    minimum_clearance = float("inf")
    for _ in range(40):
        _, _, terminated, truncated, info = env.step(env.rule_based_action())
        distance = float(np.linalg.norm(np.array([env.ego_vehicle.x, env.ego_vehicle.y]) - obstacle_position))
        minimum_clearance = min(minimum_clearance, distance)
        assert not info["collision"]
        assert not terminated
        assert not truncated

    assert minimum_clearance > 1.6
    assert env.ego_route.nodes == route
    assert env.collision_count == 0
    env.close()


def test_default_rule_based_demo_keeps_moving_on_its_route():
    env = UrbanDrivingEnv(seed=101, algorithm="rule_based", num_vehicles=1, num_pedestrians=0, num_obstacles=1)
    start = np.array([env.ego_vehicle.x, env.ego_vehicle.y])
    for _ in range(60):
        _, _, terminated, truncated, info = env.step(env.rule_based_action())
        assert not terminated
        assert not truncated
        assert not info["collision"]
    end = np.array([env.ego_vehicle.x, env.ego_vehicle.y])
    assert np.linalg.norm(end - start) > 10.0
    assert info["route_progress"] > 0.1
    env.close()


def test_demo_showcase_passes_parked_vehicle_and_completes_route():
    from scripts.urban_visual_demo import add_route_showcase_vehicle

    env = UrbanDrivingEnv(seed=101, algorithm="rule_based", num_vehicles=1, num_pedestrians=2, num_obstacles=0)
    add_route_showcase_vehicle(env)
    seen_avoidance = set()
    for _ in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(env.rule_based_action())
        if info.get("avoiding"):
            seen_avoidance.add(info["avoiding"])
        if terminated or truncated:
            break

    assert info["route_complete"]
    assert info["collision_count"] == 0
    assert "parked_car" in seen_avoidance
    env.close()


def test_demo_terminal_episode_is_recorded_and_never_steps_again():
    from scripts.urban_visual_demo import UrbanSimulationApp

    class FakeRoot:
        def __init__(self):
            self.scheduled = []
            self.cancelled = []

        def after(self, delay, callback):
            self.scheduled.append((delay, callback))
            return len(self.scheduled)

        def after_cancel(self, callback_id):
            self.cancelled.append(callback_id)

    class Value:
        def __init__(self, value=None):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    class Button:
        def configure(self, **kwargs):
            self.text = kwargs.get("text")

    class FakeEnvironment:
        episode_done = False
        max_steps = 5
        collision_count = 1
        offroad = False
        pedestrian_safety_events = 0
        ego_start, ego_goal = "A", "B"
        ego_vehicle = type("Vehicle", (), {"velocity": 0.0})()

        def rule_based_action(self):
            return 0

        def step(self, _action):
            self.steps = getattr(self, "steps", 0) + 1
            self.episode_done = True
            return np.zeros(1), -1.0, True, False, {
                "collision": True, "collision_count": 1, "offroad": False,
                "route_complete": False, "route": ("A", "B"), "avoiding": None,
                "route_progress": 0.2, "traffic_light_state": "green",
                "pedestrian_collision": False,
            }

    app = UrbanSimulationApp.__new__(UrbanSimulationApp)
    app.root = FakeRoot()
    app.closed = False
    app.state = "RUNNING"
    app._after_id = None
    app.environment = FakeEnvironment()
    app.model = None
    app.observation = np.zeros(1)
    app.algorithm_var = Value("rule_based")
    app.speed_var = Value(4)
    app.pause_button = Button()
    app.status_var = Value("")
    app.info_vars = {key: Value("") for key in (
        "route", "speed", "progress", "reward", "collisions", "pedestrians",
        "offroad", "signal", "step", "device",
    )}
    app.episode = 1
    app.steps = 0
    app.reward_total = 0.0
    app.episode_results = []
    app.renderer = None
    app._draw = lambda: None
    app._update_info = lambda _info: None

    app._tick()
    assert app.state == "TERMINATED"
    assert app.environment.steps == 1
    assert len(app.episode_results) == 1
    assert app.episode_results[0]["reason"] == "collision"
    assert not app.root.scheduled

    app._tick()
    assert app.environment.steps == 1


def test_demo_terminal_start_resets_once_and_schedules_one_callback():
    from scripts.urban_visual_demo import UrbanSimulationApp

    class FakeRoot:
        def __init__(self):
            self.calls = []

        def after(self, delay, callback):
            self.calls.append((delay, callback))
            return len(self.calls)

    class Value:
        def __init__(self, value=None):
            self.value = value

        def set(self, value):
            self.value = value

    class Button:
        def configure(self, **kwargs):
            self.text = kwargs.get("text")

    app = UrbanSimulationApp.__new__(UrbanSimulationApp)
    app.root = FakeRoot()
    app.closed = False
    app.state = "TERMINATED"
    app._after_id = None
    app.environment = type("Environment", (), {"episode_done": True})()
    app.pause_button = Button()
    app.status_var = Value("")
    app._reset_episode = lambda *, increment: setattr(app, "reset_count", getattr(app, "reset_count", 0) + int(increment)) or setattr(app.environment, "episode_done", False)

    app.start()
    app.start()
    assert app.reset_count == 1
    assert app.state == "RUNNING"
    assert len(app.root.calls) == 1


def test_urban_observation_preserves_signed_navigation_errors():
    env = UrbanDrivingEnv(seed=68, algorithm="ppo", num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    env.static_obstacles = []
    route_point = env.ego_route.points[min(8, len(env.ego_route.points) - 1)]
    _, _, tangent = env._route_position(env.ego_route, route_point)
    heading = math.atan2(tangent[1], tangent[0])
    normal = np.array([-tangent[1], tangent[0]])
    env.ego_vehicle.reset(*(route_point + normal * 1.0), heading + 0.25, velocity=2.0)
    observation = env._get_observation()
    assert observation.shape == (50,)
    assert env.observation_space.contains(observation)
    assert observation[34] > 0.0
    assert observation[35] > 0.0
    env.ego_vehicle.reset(*(route_point - normal * 1.0), heading - 0.25, velocity=2.0)
    observation = env._get_observation()
    assert observation[34] < 0.0
    assert observation[35] < 0.0
    env.close()


def test_urban_longitudinal_command_is_symmetric_and_keeps_dqn_mapping_separate():
    assert UrbanDrivingEnv._decode_throttle(-1.0) == (0.0, 1.0)
    assert UrbanDrivingEnv._decode_throttle(-0.5) == (0.0, 0.5)
    assert UrbanDrivingEnv._decode_throttle(0.0) == (0.0, 0.0)
    assert UrbanDrivingEnv._decode_throttle(0.5) == (0.5, 0.0)
    assert UrbanDrivingEnv._decode_throttle(1.0) == (1.0, 0.0)
    assert UrbanDrivingEnv._decode_dqn_longitudinal(0.0) == (0.0, 1.0)
    assert UrbanDrivingEnv._decode_dqn_longitudinal(0.1) == (0.0, pytest.approx(0.5))
    assert UrbanDrivingEnv._decode_dqn_longitudinal(0.2) == (0.0, 0.0)
    assert UrbanDrivingEnv._decode_dqn_longitudinal(1.0) == (1.0, 0.0)


@pytest.mark.parametrize("algorithm", ("dqn", "ppo", "sac", "ddpg"))
def test_urban_model_builders_match_corrected_observation_and_action_contract(algorithm):
    from autonomous_rl.agents.registry import build_model

    env = UrbanDrivingEnv(
        seed=67, algorithm=algorithm, num_vehicles=1, num_pedestrians=0, num_obstacles=0,
    )
    model = build_model(algorithm, env, seed=67, device="cpu")
    action, _ = model.predict(env._get_observation(), deterministic=True)
    if algorithm == "dqn":
        assert env.action_space.contains(int(np.asarray(action).item()))
    else:
        assert env.action_space.contains(np.asarray(action, dtype=np.float32))
    assert model.observation_space.shape == (50,)
    env.close()


def test_reset_can_select_a_reproducible_turn_route():
    env = UrbanDrivingEnv(seed=69, algorithm="ppo", num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    observation, info = env.reset(seed=69, options={"start_node": "A", "goal_node": "L"})
    assert info["route"][0] == "A"
    assert info["route"][-1] == "L"
    assert env.observation_space.contains(observation)
    env.close()


def test_route_progress_hint_prevents_jump_to_a_later_crossing_segment():
    from autonomous_rl.environment.route_planner import PlannedRoute

    env = UrbanDrivingEnv(seed=70, algorithm="ppo", num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    points = np.asarray([[0, 0], [10, 0], [10, 10], [0, 10], [0, 1], [9, 1]], dtype=float)
    route = PlannedRoute(("start", "goal"), (), points, float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
    _, global_progress, _ = env._route_position(route, np.asarray([1.0, 1.0]))
    _, hinted_progress, _ = env._route_position(route, np.asarray([1.0, 1.0]), progress_hint=0.0)
    assert global_progress > 0.8
    assert hinted_progress < 0.1
    env.close()


def test_destination_only_completes_when_vehicle_arrives_slow_and_records_overshoot():
    env = UrbanDrivingEnv(seed=70, algorithm="ppo", num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    env.static_obstacles = []
    end = env.ego_route.points[-1]
    tangent = env.ego_route.points[-1] - env.ego_route.points[-2]
    tangent = tangent / np.linalg.norm(tangent)
    env.ego_vehicle.reset(*(end - tangent * 0.5), math.atan2(tangent[1], tangent[0]), velocity=0.3)
    env._previous_route_progress = 0.98
    _, _, terminated, truncated, info = env.step(np.asarray([0.0, 0.0], dtype=np.float32))
    assert info["route_complete"]
    assert info["destination_distance"] <= 2.5
    assert info["speed"] <= 0.6
    assert terminated and not truncated
    env.close()

    env = UrbanDrivingEnv(seed=71, algorithm="ppo", num_vehicles=1, num_pedestrians=0, num_obstacles=0)
    env.static_obstacles = []
    end = env.ego_route.points[-1]
    tangent = env.ego_route.points[-1] - env.ego_route.points[-2]
    tangent = tangent / np.linalg.norm(tangent)
    env.ego_vehicle.reset(*(end + tangent * 4.0), math.atan2(tangent[1], tangent[0]), velocity=0.5)
    env._previous_route_progress = 0.98
    _, _, terminated, truncated, info = env.step(np.asarray([0.0, 0.0], dtype=np.float32))
    assert info["destination_overshoot"]
    assert not info["route_complete"]
    assert terminated and not truncated
    env.close()


@pytest.mark.parametrize("object_kind", ("vehicle", "pedestrian", "static_obstacle"))
def test_avoidance_steers_around_vehicle_pedestrian_and_static_obstacle(object_kind):
    env = UrbanDrivingEnv(
        seed=49,
        algorithm="rule_based",
        num_vehicles=3 if object_kind == "vehicle" else 1,
        num_pedestrians=1 if object_kind == "pedestrian" else 0,
        num_obstacles=0,
    )
    env.static_obstacles = []
    env.traffic_vehicles = env.traffic_vehicles[:1] if object_kind == "vehicle" else []
    start = np.array([env.ego_vehicle.x, env.ego_vehicle.y])
    forward = np.array([math.cos(env.ego_vehicle.heading), math.sin(env.ego_vehicle.heading)])
    hazard = start + forward * 9.0
    if object_kind == "vehicle":
        env.traffic_vehicles[0].vehicle.reset(*hazard, 0.0, velocity=0.0)
    elif object_kind == "pedestrian":
        env.pedestrians[0].position = hazard
    else:
        env.static_obstacles = [StaticObstacle("avoidance_test", "barrier", *hazard, 0.5)]

    steering, blocked = env._obstacle_avoidance(0.0)
    assert not blocked
    assert abs(steering) > 0.5
    env.close()


def test_rule_based_traffic_vehicle_moves_on_its_route():
    env = UrbanDrivingEnv(seed=19, num_vehicles=3, num_pedestrians=0)
    npc = env.traffic_vehicles[0]
    start = np.array([npc.vehicle.x, npc.vehicle.y])
    for _ in range(10):
        env._npc_step(npc)
    end = np.array([npc.vehicle.x, npc.vehicle.y])
    assert np.linalg.norm(end - start) > 0.0
    env.close()


def test_red_signal_applies_a_braking_override():
    env = UrbanDrivingEnv(seed=20, num_vehicles=1, num_pedestrians=0)
    light = next(iter(env.traffic_lights.values()))
    light.x, light.y = 4.0, 0.0
    env.ego_vehicle.reset(0.0, 0.0, 0.0, velocity=2.5)
    _, throttle, brake = env._ego_control(19)
    assert throttle == 0.0
    assert brake == 1.0
    env.close()


def test_canvas_renderer_draws_urban_scene():
    env = UrbanDrivingEnv(seed=22, num_vehicles=3, num_pedestrians=2)
    try:
        root = tk.Tk()
    except tk.TclError as error:
        env.close()
        pytest.skip(f"Tk GUI cannot be started in this environment: {error}")
    root.withdraw()
    canvas = tk.Canvas(root, width=900, height=600)
    canvas.pack()
    root.update_idletasks()
    renderer = UrbanRenderer(canvas, env)
    renderer.draw()
    assert len(canvas.find_all()) > 100
    root.destroy()
    env.close()
