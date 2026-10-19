from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest

from autonomous_rl.environment.urban_environment import UrbanDrivingEnv
from autonomous_rl.environment.urban_map import available_maps, get_map
from autonomous_rl.environment.urban_renderer import UrbanRenderer
from autonomous_rl.supervisor import UrbanNavigationSafetySupervisor
from scripts.urban_visual_demo import UrbanSimulationApp, parse_args


def test_different_maps_produce_distinct_road_geometry_and_topology():
    """Verify that small_city_block, complex_intersections, and residential

    have genuinely different geometry, topologies, junctions, routes, and
    bounds.
    """
    map_scb = get_map("small_city_block")
    map_cplx = get_map("complex_intersections")
    map_res = get_map("residential")

    # 1. Road segment counts differ
    assert len(map_scb.roads) == 20
    assert len(map_cplx.roads) == 30
    assert len(map_res.roads) == 12

    # 2. Total node counts differ
    assert len(map_scb.nodes) == 16
    assert len(map_cplx.nodes) == 20
    assert len(map_res.nodes) == 13

    # 3. Intersections and traffic light counts / positions differ
    assert set(map_scb.intersections) != set(map_cplx.intersections)
    assert set(map_scb.intersections) != set(map_res.intersections)
    assert set(map_scb.traffic_lights) != set(map_res.traffic_lights)

    # 4. Total road network centerline length differs
    total_len_scb = sum(r.length for r in map_scb.roads)
    total_len_cplx = sum(r.length for r in map_cplx.roads)
    total_len_res = sum(r.length for r in map_res.roads)
    assert not np.isclose(total_len_scb, total_len_res, atol=10.0)
    assert not np.isclose(total_len_scb, total_len_cplx, atol=10.0)
    assert not np.isclose(total_len_cplx, total_len_res, atol=10.0)

    # 5. Environment instances instantiate distinct geometry and bounds
    env_scb = UrbanDrivingEnv(map_id="small_city_block", seed=101)
    env_res = UrbanDrivingEnv(map_id="residential", seed=101)
    try:
        env_scb.reset(seed=101)
        env_res.reset(seed=101)

        pts_scb = np.concatenate([np.asarray(r.points) for r in env_scb.urban_map.roads])
        pts_res = np.concatenate([np.asarray(r.points) for r in env_res.urban_map.roads])

        bounds_scb = (pts_scb[:, 0].min(), pts_scb[:, 1].min(), pts_scb[:, 0].max(), pts_scb[:, 1].max())
        bounds_res = (pts_res[:, 0].min(), pts_res[:, 1].min(), pts_res[:, 0].max(), pts_res[:, 1].max())

        # Bounds are measurably different
        assert bounds_scb != bounds_res
        assert not np.allclose(bounds_scb, bounds_res, atol=5.0)

        # Route geometry is different
        assert env_scb.ego_route.nodes != env_res.ego_route.nodes
        assert not np.isclose(env_scb.ego_route.length, env_res.ego_route.length, atol=2.0)
    finally:
        env_scb.close()
        env_res.close()


@pytest.fixture
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk GUI cannot be started in this environment: {error}")
    root.withdraw()
    yield root
    try:
        root.destroy()
    except Exception:
        pass


def test_urban_simulation_app_gui_dropdown_map_switching(tk_root):
    """Verify that selecting maps via GUI dropdown reloads the environment and

    renderer with distinct geometry, route, and canvas items.
    """
    args = argparse.Namespace(
        algorithm="rule_based",
        urban_model_root="models/urban_v3/runs",
        seed=101,
        map_id="residential",
        scenario="CLEAN_BASELINE",
        vehicles=3,
        traffic="low",
        pedestrians=1,
        obstacles=1,
        showcase_obstacle=False,
        presentation_demo=True,
        supervisor=True,
        checkpoint=None,
        demo_assist=False,
        autostart=False,
    )
    app = UrbanSimulationApp(tk_root, args)
    tk_root.update()

    # Initial state is residential
    assert app.map_var.get() == "residential"
    assert app.environment.map_id == "residential"
    initial_roads = len(app.environment.urban_map.roads)
    initial_bounds = app.renderer._bounds
    assert initial_roads == 12

    # 1. Switch dropdown to small_city_block
    app.map_var.set("small_city_block")
    app._reload()
    tk_root.update()

    assert app.map_var.get() == "small_city_block"
    assert app.environment.map_id == "small_city_block"
    assert len(app.environment.urban_map.roads) == 20
    assert app.renderer._bounds != initial_bounds

    # 2. Switch dropdown to complex_intersections
    app.map_var.set("complex_intersections")
    app._reload()
    tk_root.update()

    assert app.map_var.get() == "complex_intersections"
    assert app.environment.map_id == "complex_intersections"
    assert len(app.environment.urban_map.roads) == 30

    # 3. Switch back to residential
    app.map_var.set("residential")
    app._reload()
    tk_root.update()

    assert app.map_var.get() == "residential"
    assert app.environment.map_id == "residential"
    assert len(app.environment.urban_map.roads) == 12
    if app.environment is not None:
        app.environment.close()


def test_reset_and_start_rebuild_selected_map(tk_root):
    """Verify that clicking Reset or Start when dropdown map differs from env

    triggers environment reconstruction for the selected map.
    """
    args = argparse.Namespace(
        algorithm="rule_based",
        urban_model_root="models/urban_v3/runs",
        seed=101,
        map_id="residential",
        scenario="CLEAN_BASELINE",
        vehicles=3,
        traffic="low",
        pedestrians=1,
        obstacles=1,
        showcase_obstacle=False,
        presentation_demo=True,
        supervisor=True,
        checkpoint=None,
        demo_assist=False,
        autostart=False,
    )
    app = UrbanSimulationApp(tk_root, args)
    assert app.environment.map_id == "residential"

    # Change dropdown without calling _reload, then call reset_episode()
    app.map_var.set("small_city_block")
    app.reset_episode()
    tk_root.update()

    assert app.environment.map_id == "small_city_block"
    assert len(app.environment.urban_map.roads) == 20

    # Change dropdown without calling _reload, then call start()
    app.map_var.set("complex_intersections")
    app.start()
    tk_root.update()

    assert app.environment.map_id == "complex_intersections"
    assert len(app.environment.urban_map.roads) == 30
    if app.environment is not None:
        app.environment.close()


def test_cli_map_precedence_in_presentation_mode(monkeypatch):
    """Verify CLI argument defaults and precedence:

    - Default presentation-demo selects residential.
    - Explicit CLI --map selects the requested map even with --presentation-demo.
    """
    monkeypatch.setattr(sys, "argv", ["urban_visual_demo.py", "--presentation-demo", "--no-autostart"])
    args_default = parse_args()
    assert args_default.presentation_demo is True
    assert args_default.map_id == "residential"
    assert args_default.vehicles == 3
    assert args_default.traffic == "low"

    monkeypatch.setattr(
        sys, "argv", ["urban_visual_demo.py", "--presentation-demo", "--map", "small_city_block", "--no-autostart"]
    )
    args_explicit = parse_args()
    assert args_explicit.presentation_demo is True
    assert args_explicit.map_id == "small_city_block"
    assert args_explicit.vehicles == 3


def test_all_four_algorithms_run_on_switched_maps():
    """Verify that all four algorithms (DQN, PPO, SAC, DDPG) step correctly

    under the supervisor on small_city_block.
    """
    from autonomous_rl.inference import load_for_inference
    from stable_baselines3 import DDPG, DQN, PPO, SAC
    from scripts.urban_visual_demo import find_urban_checkpoint

    model_classes = {"dqn": DQN, "ppo": PPO, "sac": SAC, "ddpg": DDPG}
    urban_root = Path("models/urban_v3/runs")

    for algo in ("dqn", "ppo", "sac", "ddpg"):
        env = UrbanDrivingEnv(
            map_id="small_city_block",
            algorithm=algo,
            seed=101,
            num_vehicles=1,
            num_pedestrians=0,
            num_obstacles=0,
            traffic_density="low",
        )
        try:
            obs, info = env.reset(seed=101)
            ckpt = find_urban_checkpoint(urban_root, algo, 101)
            assert ckpt is not None, f"Checkpoint missing for {algo}"
            model, _ = load_for_inference(model_classes[algo], ckpt, env, device="cpu", seed=101)
            supervisor = UrbanNavigationSafetySupervisor(enabled=True)

            rl_action, _ = model.predict(obs, deterministic=True)
            final_action = supervisor.modify(rl_action, obs, env, algo)
            next_obs, rew, term, trunc, next_info = env.step(final_action)

            assert next_obs.shape == (50,)
            assert next_info["map_id"] == "small_city_block"
            assert np.isfinite(rew)
        finally:
            env.close()
