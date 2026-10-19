from __future__ import annotations

import math
import json
from urllib.request import urlopen

import numpy as np

from autonomous_rl.environment.urban_entities import StaticObstacle
from autonomous_rl.environment.urban_environment import URBAN_DQN_ACTIONS, UrbanDrivingEnv
from scripts.run_urban_demo import demo_assist_action, start_dashboard


def make_demo_environment() -> UrbanDrivingEnv:
    return UrbanDrivingEnv(
        map_id="residential",
        algorithm="dqn",
        seed=202,
        num_vehicles=1,
        num_pedestrians=0,
        num_obstacles=0,
        traffic_density="low",
    )


def test_demo_assist_only_changes_clear_road_longitudinal_action():
    environment = make_demo_environment()
    try:
        environment.reset(seed=202, options={"start_node": "west_end", "goal_node": "east_end"})
        dqn_action = 18 + 2  # zero steering, coast

        assert demo_assist_action(environment, dqn_action, enabled=False) == dqn_action
        assisted_action = demo_assist_action(environment, dqn_action, enabled=True)
        assert assisted_action == 18 + 3
        assert URBAN_DQN_ACTIONS[assisted_action][0] == URBAN_DQN_ACTIONS[dqn_action][0]
        assert URBAN_DQN_ACTIONS[assisted_action][1] == 0.45
        assert demo_assist_action(environment, 18 + 3, enabled=True) == 18 + 3
    finally:
        environment.close()


def test_demo_assist_never_overrides_a_nearby_obstacle_or_red_signal():
    environment = make_demo_environment()
    try:
        environment.reset(seed=202, options={"start_node": "west_end", "goal_node": "east_end"})
        dqn_action = 20
        position = np.array([environment.ego_vehicle.x, environment.ego_vehicle.y])
        forward = np.array([math.cos(environment.ego_vehicle.heading), math.sin(environment.ego_vehicle.heading)])
        obstacle_position = position + forward * 3.0
        environment.static_obstacles = [
            StaticObstacle("test_obstacle", "barrier", *obstacle_position, 0.5)
        ]
        assert demo_assist_action(environment, dqn_action, enabled=True) == dqn_action

        environment.static_obstacles = []

        class RedSignal:
            x = float(position[0] + forward[0] * 5.0)
            y = float(position[1] + forward[1] * 5.0)

            @staticmethod
            def state_for_heading(_heading):
                return "red"

        environment.traffic_lights = {"demo_red": RedSignal()}
        assert demo_assist_action(environment, dqn_action, enabled=True) == dqn_action
    finally:
        environment.close()


def test_demo_assist_preserves_dqn_steering_and_brakes_for_destination_stop():
    environment = make_demo_environment()
    try:
        environment.reset(seed=202, options={"start_node": "west_end", "goal_node": "east_end"})
        environment.ego_vehicle.reset(42.0, 0.0, 0.0, velocity=10.0)
        dqn_action = 40  # full-right steering with forward throttle

        assisted_action = demo_assist_action(environment, dqn_action, enabled=True)

        assert URBAN_DQN_ACTIONS[assisted_action][0] == URBAN_DQN_ACTIONS[dqn_action][0]
        assert URBAN_DQN_ACTIONS[assisted_action][1] == 0.0
    finally:
        environment.close()


def test_live_dashboard_serves_the_page_and_current_state():
    state = {"total_steps": 4, "destination_completed": False}
    server, url = start_dashboard(state)
    try:
        with urlopen(url, timeout=2) as response:
            page = response.read().decode("utf-8")
        with urlopen(url + "state", timeout=2) as response:
            served_state = json.loads(response.read())

        assert "URBAN_V3" in page
        assert "ROUTE PROGRESS" in page
        assert served_state == state
    finally:
        server.shutdown()
        server.server_close()
