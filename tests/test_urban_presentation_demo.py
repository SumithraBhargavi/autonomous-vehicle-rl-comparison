from __future__ import annotations

import math

import numpy as np

from autonomous_rl.environment.urban_entities import StaticObstacle
from autonomous_rl.environment.urban_environment import URBAN_DQN_ACTIONS, UrbanDrivingEnv
from scripts.urban_visual_demo import _prepare_presentation_actors, presentation_demo_action


def make_presentation_environment() -> UrbanDrivingEnv:
    return UrbanDrivingEnv(
        map_id="residential",
        algorithm="dqn",
        seed=207,
        num_vehicles=3,
        num_pedestrians=0,
        num_obstacles=0,
        traffic_density="low",
    )


def test_presentation_assist_waits_for_sustained_coasting_and_preserves_steering():
    environment = make_presentation_environment()
    try:
        environment.reset(seed=207, options={"start_node": "west_end", "goal_node": "east_end"})
        environment.ego_vehicle.state.velocity = 4.0
        requested = 18 + 2
        for coast_steps in range(3):
            action, next_coast_steps = presentation_demo_action(
                environment, requested, coast_steps, enabled=True
            )
            assert action == requested
            assert next_coast_steps == coast_steps + 1

        action, next_coast_steps = presentation_demo_action(
            environment, requested, 3, enabled=True
        )
        assert URBAN_DQN_ACTIONS[action][0] == URBAN_DQN_ACTIONS[requested][0]
        assert URBAN_DQN_ACTIONS[action][1] == 0.45
        assert next_coast_steps == 0
        assert presentation_demo_action(environment, requested, 10, enabled=False) == (requested, 0)
    finally:
        environment.close()


def test_presentation_assist_never_overrides_nearby_signal_or_road_user():
    environment = make_presentation_environment()
    try:
        environment.reset(seed=207, options={"start_node": "west_end", "goal_node": "east_end"})
        requested = 20
        position = np.array([environment.ego_vehicle.x, environment.ego_vehicle.y])
        forward = np.array([
            math.cos(environment.ego_vehicle.heading), math.sin(environment.ego_vehicle.heading)
        ])
        environment.static_obstacles = [
            StaticObstacle("test_vehicle", "vehicle", *(position + forward * 5.0), 1.25)
        ]
        assert presentation_demo_action(environment, requested, 20, enabled=True) == (requested, 0)

        environment.static_obstacles = []

        class RedSignal:
            x = float(position[0] + forward[0] * 5.0)
            y = float(position[1] + forward[1] * 5.0)

            @staticmethod
            def state_for_heading(_heading):
                return "red"

        environment.traffic_lights = {"demo_red": RedSignal()}
        assert presentation_demo_action(environment, requested, 20, enabled=True) == (requested, 0)
    finally:
        environment.close()


def test_presentation_scene_keeps_existing_actors_but_places_them_off_the_ego_path():
    environment = make_presentation_environment()
    try:
        environment.num_pedestrians = 1
        environment.num_obstacles = 1
        environment.reset(seed=207, options={"start_node": "west_end", "goal_node": "east_end"})

        _prepare_presentation_actors(environment)

        assert len(environment.traffic_vehicles) == 2
        assert len(environment.pedestrians) == 1
        assert environment.pedestrians[0].crosswalk_id == "park_crossing"
        assert len(environment.static_obstacles) == 1
        assert environment.static_obstacles[0].y >= 4.0
        assert all(light.elapsed == 3.5 for light in environment.traffic_lights.values())
        assert environment.traffic_lights
        assert environment.show_lidar
    finally:
        environment.close()
