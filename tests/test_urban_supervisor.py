from __future__ import annotations

import math
import numpy as np
import pytest

from autonomous_rl.environment.urban_entities import Pedestrian, StaticObstacle
from autonomous_rl.environment.urban_environment import (
    URBAN_DQN_ACTIONS,
    UrbanDrivingEnv,
)
from autonomous_rl.supervisor import (
    SupervisorInterventions,
    UrbanNavigationSafetySupervisor,
)


@pytest.fixture
def clean_env() -> UrbanDrivingEnv:
    env = UrbanDrivingEnv(
        map_id="small_city_block",
        algorithm="ppo",
        seed=101,
        num_vehicles=1,
        num_pedestrians=0,
        num_obstacles=0,
        traffic_density="low",
    )
    env.reset(seed=101)
    yield env
    env.close()


def test_01_clear_road_rl_throttle_preserved(clean_env: UrbanDrivingEnv):
    """1. Clear road + RL throttle -> RL action preserved."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    obs = clean_env._get_observation()
    # Continuous policy proposing forward throttle along current heading
    rl_action = np.array([0.0, 0.5], dtype=np.float32)
    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")

    assert np.isclose(final_action[0], rl_action[0], atol=1e-3)
    assert np.isclose(final_action[1], rl_action[1], atol=1e-3)
    assert supervisor.interventions.total_interventions == 0
    assert supervisor.interventions.rl_accepted_steps == 1


def test_02_clear_road_rl_braking_triggers_stuck_recovery(clean_env: UrbanDrivingEnv):
    """2. Clear road + RL braking forever -> stuck recovery eventually activates."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    obs = clean_env._get_observation()
    rl_action = np.array([0.0, -0.8], dtype=np.float32)

    # First few steps: RL braking is preserved
    for _ in range(5):
        clean_env.ego_vehicle.state.velocity = 0.0
        final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")
        assert np.isclose(final_action[1], -0.8, atol=1e-3)

    # Repeated stationary steps: stuck recovery activates
    for _ in range(25):
        clean_env.ego_vehicle.state.velocity = 0.0
        final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")

    assert supervisor.interventions.stuck_recovery_interventions > 0
    assert final_action[1] > 0.0  # Positive throttle applied for forward recovery


def test_03_red_light_triggers_braking(clean_env: UrbanDrivingEnv):
    """3. Red light + RL throttle -> supervisor brakes."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    pos = np.array([clean_env.ego_vehicle.x, clean_env.ego_vehicle.y])
    heading = clean_env.ego_vehicle.heading
    forward = np.array([math.cos(heading), math.sin(heading)])

    class MockRedLight:
        x = float(pos[0] + forward[0] * 5.0)
        y = float(pos[1] + forward[1] * 5.0)
        def state_for_heading(self, _h):
            return "red"

    clean_env.traffic_lights = {"test_light": MockRedLight()}
    obs = clean_env._get_observation()
    rl_action = np.array([0.0, 0.8], dtype=np.float32)

    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")
    assert final_action[1] == -1.0
    assert supervisor.interventions.red_light_interventions > 0


def test_04_green_light_rl_braking_not_overridden_immediately(clean_env: UrbanDrivingEnv):
    """4. Green light + RL braking -> supervisor does NOT unnecessarily override immediately."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    pos = np.array([clean_env.ego_vehicle.x, clean_env.ego_vehicle.y])
    heading = clean_env.ego_vehicle.heading
    forward = np.array([math.cos(heading), math.sin(heading)])

    class MockGreenLight:
        x = float(pos[0] + forward[0] * 5.0)
        y = float(pos[1] + forward[1] * 5.0)
        def state_for_heading(self, _h):
            return "green"

    clean_env.traffic_lights = {"test_light": MockGreenLight()}
    clean_env.ego_vehicle.state.velocity = 2.0  # Moving, not stationary
    obs = clean_env._get_observation()
    rl_action = np.array([0.0, -0.5], dtype=np.float32)

    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")
    # Action remains braking, no red-light intervention
    assert np.isclose(final_action[1], -0.5, atol=1e-3)
    assert supervisor.interventions.red_light_interventions == 0


def test_05_pedestrian_in_path_triggers_braking(clean_env: UrbanDrivingEnv):
    """5. Pedestrian in path + throttle -> braking intervention."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    pos = np.array([clean_env.ego_vehicle.x, clean_env.ego_vehicle.y])
    heading = clean_env.ego_vehicle.heading
    forward = np.array([math.cos(heading), math.sin(heading)])

    ped_pos = pos + forward * 4.0
    ped = Pedestrian(
        pedestrian_id=1,
        crosswalk_id="crosswalk_1",
        position=ped_pos.copy(),
        start=ped_pos.copy(),
        end=ped_pos.copy(),
        speed=1.0,
        wait_remaining=0.0,
        radius=0.4,
    )
    clean_env.pedestrians = [ped]
    obs = clean_env._get_observation()
    rl_action = np.array([0.0, 0.6], dtype=np.float32)

    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")
    assert final_action[1] == -1.0
    assert supervisor.interventions.pedestrian_interventions > 0


def test_06_pedestrian_outside_path_no_unnecessary_braking(clean_env: UrbanDrivingEnv):
    """6. Pedestrian outside path -> no unnecessary braking."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    pos = np.array([clean_env.ego_vehicle.x, clean_env.ego_vehicle.y])
    heading = clean_env.ego_vehicle.heading
    left = np.array([-math.sin(heading), math.cos(heading)])

    # Place pedestrian 4 meters laterally to the side (sidewalk)
    ped_pos = pos + left * 4.0
    ped = Pedestrian(
        pedestrian_id=2,
        crosswalk_id="crosswalk_2",
        position=ped_pos.copy(),
        start=ped_pos.copy(),
        end=ped_pos.copy(),
        speed=1.0,
        wait_remaining=0.0,
        radius=0.4,
    )
    clean_env.pedestrians = [ped]
    clean_env.ego_vehicle.state.velocity = 2.0
    obs = clean_env._get_observation()
    rl_action = np.array([0.0, 0.5], dtype=np.float32)

    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")
    assert np.isclose(final_action[1], 0.5, atol=1e-3)
    assert supervisor.interventions.pedestrian_interventions == 0


def test_07_obstacle_directly_ahead_triggers_safety(clean_env: UrbanDrivingEnv):
    """7. Obstacle directly ahead -> safety intervention."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    pos = np.array([clean_env.ego_vehicle.x, clean_env.ego_vehicle.y])
    heading = clean_env.ego_vehicle.heading
    forward = np.array([math.cos(heading), math.sin(heading)])

    obs_pos = pos + forward * 4.0
    obstacle = StaticObstacle("test_obs", "barrier", float(obs_pos[0]), float(obs_pos[1]), 0.6)
    clean_env.static_obstacles = [obstacle]
    clean_env.ego_vehicle.state.velocity = 2.5
    obs = clean_env._get_observation()
    rl_action = np.array([0.0, 0.7], dtype=np.float32)

    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")
    assert final_action[1] <= 0.0  # Decelerates or brakes
    assert supervisor.interventions.obstacle_interventions > 0


def test_08_obstacle_with_lateral_clearance_no_unnecessary_stop(clean_env: UrbanDrivingEnv):
    """8. Obstacle with safe lateral clearance -> no unnecessary stop."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    pos = np.array([clean_env.ego_vehicle.x, clean_env.ego_vehicle.y])
    heading = clean_env.ego_vehicle.heading
    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-math.sin(heading), math.cos(heading)])

    # Obstacle 5m ahead but 3.5m laterally clear
    obs_pos = pos + forward * 5.0 + left * 3.5
    obstacle = StaticObstacle("test_obs_clear", "barrier", float(obs_pos[0]), float(obs_pos[1]), 0.5)
    clean_env.static_obstacles = [obstacle]
    clean_env.ego_vehicle.state.velocity = 2.0
    obs = clean_env._get_observation()
    rl_action = np.array([0.0, 0.4], dtype=np.float32)

    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")
    assert np.isclose(final_action[1], 0.4, atol=1e-3)
    assert supervisor.interventions.obstacle_interventions == 0


def test_09_vehicle_near_road_boundary_steering_correction(clean_env: UrbanDrivingEnv):
    """9. Vehicle near road boundary -> steering correction."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    pos = np.array([clean_env.ego_vehicle.x, clean_env.ego_vehicle.y])
    _, road, projected, tangent = clean_env.road_network.nearest_road(pos)
    # Move vehicle laterally close to edge of road
    clean_env.ego_vehicle.state.y = float(projected[1] + (road.width / 2.0 - 0.2))
    clean_env.ego_vehicle.state.velocity = 3.0
    obs = clean_env._get_observation()

    # RL steering pushes further towards the boundary (negative steer away from road center)
    rl_action = np.array([-1.0, 0.5], dtype=np.float32)
    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")

    # Supervisor corrects steering inward toward road center
    assert supervisor.interventions.road_safety_corrections > 0
    assert final_action[0] > rl_action[0]


def test_10_vehicle_safely_following_route_rl_preserved(clean_env: UrbanDrivingEnv):
    """10. Vehicle safely following route -> RL action preserved."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    clean_env.ego_vehicle.state.velocity = 3.0
    obs = clean_env._get_observation()

    # Route-following steering
    route_steer, _ = clean_env._controller(
        clean_env.ego_vehicle, clean_env.ego_route, clean_env.ego_waypoint_index
    )
    rl_action = np.array([route_steer, 0.4], dtype=np.float32)
    final_action = supervisor.modify(rl_action, obs, clean_env, "ppo")

    assert np.isclose(final_action[0], rl_action[0], atol=1e-2)
    assert np.isclose(final_action[1], rl_action[1], atol=1e-2)
    assert supervisor.interventions.nav_corrections == 0


def test_11_destination_reached_normal_termination(clean_env: UrbanDrivingEnv):
    """11. Destination reached -> episode terminates normally."""
    # Place vehicle directly at final route waypoint with low speed
    dest = clean_env.ego_route.points[-1]
    clean_env.ego_vehicle.state.x = float(dest[0])
    clean_env.ego_vehicle.state.y = float(dest[1])
    clean_env.ego_vehicle.state.velocity = 0.5
    clean_env._previous_route_progress = 0.99

    action = np.array([0.0, 0.0], dtype=np.float32)
    _, _, terminated, _, info = clean_env.step(action)

    assert info.get("route_complete") is True
    assert terminated is True


def test_12_supervisor_disabled_pure_rl():
    """12. Supervisor disabled -> exact existing RL-only behavior."""
    env = UrbanDrivingEnv(map_id="small_city_block", algorithm="ppo", seed=101)
    try:
        env.reset(seed=101)
        supervisor = UrbanNavigationSafetySupervisor(enabled=False)
        obs = env._get_observation()
        # Even with unsafe RL action, disabled supervisor returns RL action verbatim
        rl_action = np.array([0.9, 0.9], dtype=np.float32)
        final_action = supervisor.modify(rl_action, obs, env, "ppo")
        assert np.array_equal(final_action, rl_action)
        assert supervisor.interventions.total_interventions == 0
        assert supervisor.interventions.rl_accepted_steps == 1
    finally:
        env.close()


def test_13_dqn_42_action_mapping_validity(clean_env: UrbanDrivingEnv):
    """13. DQN 42-action mapping remains valid."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    obs = clean_env._get_observation()

    for dqn_idx in [0, 5, 12, 18, 24, 30, 41]:
        final_action = supervisor.modify(dqn_idx, obs, clean_env, "dqn")
        assert isinstance(final_action, (int, np.integer))
        assert 0 <= final_action < len(URBAN_DQN_ACTIONS)


def test_14_continuous_action_contract_validity(clean_env: UrbanDrivingEnv):
    """14. PPO/SAC/DDPG continuous action contract remains valid."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    obs = clean_env._get_observation()

    for algo in ["ppo", "sac", "ddpg"]:
        rl_action = np.array([0.2, 0.5], dtype=np.float32)
        final_action = supervisor.modify(rl_action, obs, clean_env, algo)
        assert isinstance(final_action, np.ndarray)
        assert final_action.shape == (2,)
        assert -1.0 <= final_action[0] <= 1.0
        assert -1.0 <= final_action[1] <= 1.0


def test_15_all_four_algorithms_same_supervisor_interface(clean_env: UrbanDrivingEnv):
    """15. All four algorithms use the exact same supervisor interface."""
    supervisor = UrbanNavigationSafetySupervisor(enabled=True)
    obs = clean_env._get_observation()

    # DQN (discrete action integer)
    act_dqn = supervisor.modify(18, obs, clean_env, "dqn")
    assert isinstance(act_dqn, (int, np.integer))

    # PPO (continuous action)
    act_ppo = supervisor.modify(np.array([0.0, 0.3], dtype=np.float32), obs, clean_env, "ppo")
    assert isinstance(act_ppo, np.ndarray)

    # SAC (continuous action)
    act_sac = supervisor.modify(np.array([0.0, 0.3], dtype=np.float32), obs, clean_env, "sac")
    assert isinstance(act_sac, np.ndarray)

    # DDPG (continuous action)
    act_ddpg = supervisor.modify(np.array([0.0, 0.3], dtype=np.float32), obs, clean_env, "ddpg")
    assert isinstance(act_ddpg, np.ndarray)
