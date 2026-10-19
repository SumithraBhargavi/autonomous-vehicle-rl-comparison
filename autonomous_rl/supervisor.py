from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from autonomous_rl.environment.urban_entities import Pedestrian, StaticObstacle
from autonomous_rl.environment.urban_environment import (
    URBAN_DQN_ACTIONS,
    URBAN_DQN_LONGITUDINAL_COMMANDS,
    UrbanDrivingEnv,
)


@dataclass
class SupervisorInterventions:
    total_steps: int = 0
    rl_accepted_steps: int = 0
    nav_corrections: int = 0
    road_safety_corrections: int = 0
    red_light_interventions: int = 0
    pedestrian_interventions: int = 0
    obstacle_interventions: int = 0
    traffic_vehicle_interventions: int = 0
    stuck_recovery_interventions: int = 0
    emergency_braking_interventions: int = 0
    total_interventions: int = 0

    @property
    def intervention_rate(self) -> float:
        return float(self.total_interventions) / max(1, self.total_steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "rl_accepted_steps": self.rl_accepted_steps,
            "nav_corrections": self.nav_corrections,
            "road_safety_corrections": self.road_safety_corrections,
            "red_light_interventions": self.red_light_interventions,
            "pedestrian_interventions": self.pedestrian_interventions,
            "obstacle_interventions": self.obstacle_interventions,
            "traffic_vehicle_interventions": self.traffic_vehicle_interventions,
            "stuck_recovery_interventions": self.stuck_recovery_interventions,
            "emergency_braking_interventions": self.emergency_braking_interventions,
            "total_interventions": self.total_interventions,
            "intervention_rate": self.intervention_rate,
        }

    def reset(self) -> None:
        self.total_steps = 0
        self.rl_accepted_steps = 0
        self.nav_corrections = 0
        self.road_safety_corrections = 0
        self.red_light_interventions = 0
        self.pedestrian_interventions = 0
        self.obstacle_interventions = 0
        self.traffic_vehicle_interventions = 0
        self.stuck_recovery_interventions = 0
        self.emergency_braking_interventions = 0
        self.total_interventions = 0


class UrbanNavigationSafetySupervisor:
    """Algorithm-agnostic Rule-based Navigation + Safety Supervisor for Demonstration Mode.

    Wraps RL policy predictions (DQN, PPO, SAC, DDPG) in demonstration mode.
    Preserves RL action whenever safe; intervenes only upon defined navigation/safety triggers.
    All interventions are transparently accounted.
    """

    def __init__(self, *, enabled: bool = True):
        self.enabled = bool(enabled)
        self.interventions = SupervisorInterventions()
        self.waypoint_index: int = 1
        self.stationary_steps: int = 0
        self.last_progress: float = 0.0
        self.steps_without_progress: int = 0
        self.active_overrides: list[str] = []
        self.last_rl_action: Any = None
        self.last_final_action: Any = None
        self.last_decoded_rl: tuple[float, float] = (0.0, 0.0)
        self.last_decoded_final: tuple[float, float] = (0.0, 0.0)

    def reset_episode(self) -> None:
        """Reset internal per-episode tracking while retaining cumulative accounting if needed."""
        self.waypoint_index = 1
        self.stationary_steps = 0
        self.last_progress = 0.0
        self.steps_without_progress = 0
        self.active_overrides = []
        self.last_rl_action = None
        self.last_final_action = None
        self.last_decoded_rl = (0.0, 0.0)
        self.last_decoded_final = (0.0, 0.0)

    @staticmethod
    def decode_action(action: Any, algorithm: str, env: UrbanDrivingEnv) -> tuple[float, float]:
        """Decode native algorithm action into normalized physical (steering, longitudinal).

        steering: [-1.0, 1.0]
        longitudinal: [-1.0, 1.0] where -1 is full brake, 0 is coast, +1 is full throttle.
        """
        algo = algorithm.lower()
        if algo == "dqn":
            action_idx = int(np.asarray(action).item())
            steer, raw_long = URBAN_DQN_ACTIONS[action_idx]
            thr, brk = env._decode_dqn_longitudinal(raw_long)
            longitudinal = float(thr if thr > 0.0 else -brk)
            return float(steer), longitudinal
        else:
            arr = np.asarray(action, dtype=np.float32).reshape(2)
            return float(arr[0]), float(arr[1])

    @staticmethod
    def encode_action(steering: float, longitudinal: float, algorithm: str) -> Any:
        """Encode normalized physical (steering, longitudinal) into native algorithm action."""
        algo = algorithm.lower()
        steering = float(np.clip(steering, -1.0, 1.0))
        longitudinal = float(np.clip(longitudinal, -1.0, 1.0))

        if algo == "dqn":
            # Map longitudinal [-1, 1] to raw DQN command in [0, 1]:
            # if long < 0: raw = 0.2 * (1.0 - abs(long)) -> [0.0, 0.2]
            # if long >= 0: raw = 0.2 + 0.8 * long -> [0.2, 1.0]
            if longitudinal < 0.0:
                raw_long = 0.2 * (1.0 - abs(longitudinal))
            else:
                raw_long = 0.2 + 0.8 * longitudinal

            steer_bins = np.linspace(-1.0, 1.0, 7)
            steer_idx = int(np.argmin(np.abs(steer_bins - steering)))
            long_bins = np.asarray(URBAN_DQN_LONGITUDINAL_COMMANDS, dtype=float)
            long_idx = int(np.argmin(np.abs(long_bins - raw_long)))
            return int(steer_idx * 6 + long_idx)
        else:
            return np.array([steering, longitudinal], dtype=np.float32)

    def modify(
        self,
        rl_action: Any,
        observation: np.ndarray,
        environment: UrbanDrivingEnv,
        algorithm: str,
    ) -> Any:
        """Evaluate RL action and produce final safe action for demonstration mode."""
        if not self.enabled:
            self.interventions.total_steps += 1
            self.interventions.rl_accepted_steps += 1
            self.active_overrides = []
            self.last_rl_action = rl_action
            self.last_final_action = rl_action
            return rl_action

        env = environment
        rl_steer, rl_long = self.decode_action(rl_action, algorithm, env)
        self.last_decoded_rl = (rl_steer, rl_long)

        steer = rl_steer
        longitudinal = rl_long
        overrides: list[str] = []

        pos = np.array([env.ego_vehicle.x, env.ego_vehicle.y], dtype=float)
        heading = float(env.ego_vehicle.heading)
        v = float(env.ego_vehicle.velocity)
        forward = np.array([math.cos(heading), math.sin(heading)])
        left = np.array([-forward[1], forward[0]])

        # Progress tracking for stuck detection
        current_progress = float(getattr(env, "_previous_route_progress", 0.0))
        if current_progress > self.last_progress + 0.003:
            self.last_progress = current_progress
            self.steps_without_progress = 0
        else:
            self.steps_without_progress += 1

        if v < 0.2:
            self.stationary_steps += 1
        else:
            self.stationary_steps = 0

        # =========================================================================
        # 1. PEDESTRIAN SAFETY SUPERVISION
        # =========================================================================
        for ped in env.pedestrians:
            delta = ped.position - pos
            d_fwd = float(np.dot(delta, forward))
            d_lat = float(np.dot(delta, left))
            dist = float(np.linalg.norm(delta))
            corridor_lat = ped.radius + 1.25

            # Pedestrian directly in or entering forward corridor
            if 0.0 < d_fwd < 8.5 and abs(d_lat) < corridor_lat:
                if dist < 3.0 or d_fwd < 2.5:
                    longitudinal = -1.0
                    overrides.append("emergency_braking")
                    overrides.append("pedestrian")
                elif d_fwd < 6.0 and v > 0.8:
                    longitudinal = -1.0
                    overrides.append("pedestrian")
                elif d_fwd < 8.5 and v > 2.0:
                    longitudinal = min(longitudinal, 0.0)
                    overrides.append("pedestrian")

        # =========================================================================
        # 2. STATIC OBSTACLE SAFETY SUPERVISION
        # =========================================================================
        for obstacle in env.static_obstacles:
            delta = np.array([obstacle.x, obstacle.y], dtype=float) - pos
            d_fwd = float(np.dot(delta, forward))
            d_lat = float(np.dot(delta, left))
            obs_lat = obstacle.radius + 1.15
            obs_clearance = obstacle.radius + 2.8

            # If obstacle is ahead and within safe lateral envelope:
            if 0.0 < d_fwd < 16.0 and abs(d_lat) < obs_clearance:
                avoid_sign = -1.0 if d_lat >= 0.0 else 1.0
                steer = avoid_sign * 0.7
                if v > 6.5:
                    longitudinal = min(longitudinal, 0.1)
                if d_fwd < 2.5 and abs(d_lat) < obs_lat:
                    longitudinal = -1.0
                    overrides.append("emergency_braking")
                elif v > 1.2 and d_fwd < 5.5 and abs(d_lat) < obs_lat:
                    longitudinal = min(longitudinal, 0.0)
                overrides.append("obstacle")

        # =========================================================================
        # 3. TRAFFIC VEHICLE (CAR-FOLLOWING) SAFETY SUPERVISION
        # =========================================================================
        for npc in env.traffic_vehicles:
            delta = np.array([npc.vehicle.x, npc.vehicle.y], dtype=float) - pos
            d_fwd = float(np.dot(delta, forward))
            d_lat = float(np.dot(delta, left))
            dist = float(np.linalg.norm(delta))

            if 0.0 < d_fwd < 9.5 and abs(d_lat) < 1.9:
                if dist < 3.0:
                    longitudinal = -1.0
                    overrides.append("emergency_braking")
                    overrides.append("traffic_vehicle")
                elif dist < 6.0 and v > npc.vehicle.velocity:
                    longitudinal = min(longitudinal, -0.6)
                    overrides.append("traffic_vehicle")
                elif dist < 8.5 and v > npc.vehicle.velocity + 1.0:
                    longitudinal = min(longitudinal, 0.0)
                    overrides.append("traffic_vehicle")

        # =========================================================================
        # 4. TRAFFIC LIGHT SUPERVISION
        # =========================================================================
        nearest_light, light_dist = env._nearest_light(pos, heading, max_distance=10.0)
        if nearest_light is not None and light_dist is not None:
            light_state = nearest_light.state_for_heading(heading)
            if light_state == "red":
                if light_dist < 8.0:
                    longitudinal = -1.0
                    overrides.append("red_light")
            elif light_state == "yellow":
                # If stopping safely is feasible without excessive jerk, brake:
                if light_dist > 4.5 and v > 1.0:
                    longitudinal = -1.0
                    overrides.append("red_light")
                # If already close (<= 4.5m), cautiously continue

        # =========================================================================
        # 5. ROAD / OFF-ROAD BOUNDARY SAFETY SUPERVISION
        # =========================================================================
        cur_clearance = env.road_network.edge_clearance(pos)
        dt_pred = 0.35
        pred_pos = pos + np.array([
            v * math.cos(heading + steer * 0.5) * dt_pred,
            v * math.sin(heading + steer * 0.5) * dt_pred,
        ])
        pred_clearance = env.road_network.edge_clearance(pred_pos)

        if cur_clearance > -0.45 or (v > 0.5 and pred_clearance > -0.2):
            _, road, projected, _ = env.road_network.nearest_road(pos)
            to_road = projected - pos
            to_road_lat = float(np.dot(to_road, left))
            safe_steer_dir = 1.0 if to_road_lat > 0.0 else -1.0

            # Intervene if RL steering points further off-road or fails to turn inward
            if (safe_steer_dir > 0 and steer < 0.2) or (safe_steer_dir < 0 and steer > -0.2):
                steer = float(np.clip(0.3 * steer + 0.7 * (safe_steer_dir * 0.7), -1.0, 1.0))
                if v > 2.5:
                    longitudinal = min(longitudinal, 0.1)
                overrides.append("road_safety")

        # =========================================================================
        # 6. NAVIGATION SUPERVISION (ROUTE FOLLOWING & WAYPOINT TRACKING)
        # =========================================================================
        route_steer = rl_steer
        if env.ego_route is not None and len(env.ego_route.points) > 1:
            points = np.asarray(env.ego_route.points, dtype=float)
            # Advance waypoint index if ego is close or past the current waypoint
            while self.waypoint_index < len(points) - 1:
                target_pt = points[self.waypoint_index]
                delta_wp = target_pt - pos
                dist_wp = float(np.linalg.norm(delta_wp))
                dot_wp = float(np.dot(delta_wp, forward))
                if dist_wp < 3.5 or (dot_wp < 0.0 and dist_wp < 15.0):
                    self.waypoint_index += 1
                else:
                    break

            env.ego_waypoint_index = self.waypoint_index
            target_pt = points[self.waypoint_index]
            desired_heading = math.atan2(target_pt[1] - pos[1], target_pt[0] - pos[0])
            heading_error = env._wrap_angle(desired_heading - heading)
            cte = env._signed_route_cte(pos, current_progress)
            route_steer = float(np.clip(1.5 * heading_error - 0.8 * cte, -1.0, 1.0))

            dest_pt = points[-1]
            dist_to_dest = float(np.linalg.norm(pos - dest_pt))

            drifting_away = (cte > 0.35 and rl_steer > 0.05) or (cte < -0.35 and rl_steer < -0.05)
            steer_opposes = (rl_steer * route_steer < -0.1) and (abs(route_steer) > 0.2)
            large_drift = abs(cte) > 0.5
            large_steer_err = abs(rl_steer - route_steer) > 0.5

            if "obstacle" not in overrides:
                if steer_opposes or drifting_away:
                    steer = route_steer
                    overrides.append("nav_correction")
                elif large_drift or large_steer_err:
                    steer = float(np.clip(0.15 * rl_steer + 0.85 * route_steer, -1.0, 1.0))
                    overrides.append("nav_correction")

            # Approaching destination: decelerate to arrive cleanly within stopping zone
            # Environment requires: route_progress >= 0.98, route_distance <= 2.5, velocity <= 1.0
            if dist_to_dest <= 16.0:
                target_speed = min(5.0, math.sqrt(max(0.0, 2.0 * 3.5 * max(dist_to_dest - 0.8, 0.0))))
                if v > target_speed + 0.3:
                    longitudinal = -float(np.clip((v - target_speed) / 2.0, 0.3, 1.0))
                    overrides.append("nav_correction")
                elif dist_to_dest <= 1.8 and v <= 1.0:
                    longitudinal = -0.5
                    overrides.append("nav_correction")

        # =========================================================================
        # 7. STUCK-VEHICLE RECOVERY
        # =========================================================================
        is_stalled = (
            self.stationary_steps >= 6
            or self.steps_without_progress >= 12
            or (v < 1.0 and self.steps_without_progress >= 6 and rl_long <= 0.05)
        )

        # Check for genuine safety blockers:
        critical_ped = any(
            (0.0 < float(np.dot(ped.position - pos, forward)) < 6.0)
            and (abs(float(np.dot(ped.position - pos, left))) < ped.radius + 1.2)
            for ped in env.pedestrians
        )
        critical_npc = any(
            (0.0 < float(np.dot(np.array([npc.vehicle.x, npc.vehicle.y]) - pos, forward)) < 6.0)
            and (abs(float(np.dot(np.array([npc.vehicle.x, npc.vehicle.y]) - pos, left))) < 1.8)
            for npc in env.traffic_vehicles
        )
        critical_obs = any(
            (0.0 < float(np.dot(np.array([obs.x, obs.y]) - pos, forward)) < 2.5)
            and (abs(float(np.dot(np.array([obs.x, obs.y]) - pos, left))) < obs.radius + 1.0)
            for obs in env.static_obstacles
        )
        signal_blocking = False
        if nearest_light is not None and light_dist is not None and light_dist < 8.0:
            if nearest_light.state_for_heading(heading) in ("red", "yellow"):
                signal_blocking = True

        at_destination = False
        if env.ego_route is not None:
            dest_pt = np.asarray(env.ego_route.points[-1], dtype=float)
            if float(np.linalg.norm(pos - dest_pt)) <= 2.2:
                at_destination = True

        if is_stalled and not (critical_ped or critical_npc or critical_obs or signal_blocking or at_destination):
            # Apply controlled forward throttle
            longitudinal = 0.5
            # Guide steering back to route center
            if env.ego_route is not None:
                steer = route_steer
            overrides.append("stuck_recovery")

        # =========================================================================
        # 8. ACCOUNTING & ENCODING
        # =========================================================================
        self.interventions.total_steps += 1
        unique_overrides = sorted(set(overrides))
        self.active_overrides = unique_overrides

        if not unique_overrides:
            self.interventions.rl_accepted_steps += 1
        else:
            self.interventions.total_interventions += 1
            if "nav_correction" in unique_overrides:
                self.interventions.nav_corrections += 1
            if "road_safety" in unique_overrides:
                self.interventions.road_safety_corrections += 1
            if "red_light" in unique_overrides:
                self.interventions.red_light_interventions += 1
            if "pedestrian" in unique_overrides:
                self.interventions.pedestrian_interventions += 1
            if "obstacle" in unique_overrides:
                self.interventions.obstacle_interventions += 1
            if "traffic_vehicle" in unique_overrides:
                self.interventions.traffic_vehicle_interventions += 1
            if "stuck_recovery" in unique_overrides:
                self.interventions.stuck_recovery_interventions += 1
            if "emergency_braking" in unique_overrides:
                self.interventions.emergency_braking_interventions += 1

        final_action = self.encode_action(steer, longitudinal, algorithm)
        self.last_decoded_final = (steer, longitudinal)
        self.last_rl_action = rl_action
        self.last_final_action = final_action
        return final_action
