from __future__ import annotations

import math
import tkinter as tk

import numpy as np

from autonomous_rl.environment.urban_environment import UrbanDrivingEnv


class UrbanRenderer:
    colors = {
        "background": "#17221f",
        "grass": "#385743",
        "road": "#444c4a",
        "sidewalk": "#aeb6a7",
        "edge": "#c7d1ca",
        "lane": "#d3c879",
        "crosswalk": "#f0eee3",
        "ego": "#ffb45e",
        "npc": "#5bb9d3",
        "pedestrian": "#f1e28a",
        "parked_car": "#cc736b",
        "barrier": "#ed9658",
        "cones": "#ff9a55",
        "construction_barrier": "#ed9658",
        "debris": "#b8a38a",
        "road_edge": "#8bd579",
        "vehicle_hit": "#e57668",
        "pedestrian_hit": "#f2e479",
    }

    def __init__(self, canvas: tk.Canvas, environment: UrbanDrivingEnv):
        self.canvas = canvas
        self.environment = environment
        self._cached_map_key = None
        self._bounds = (0.0, 0.0, 0.0, 0.0)

    def draw(self) -> None:
        self.canvas.delete("all")
        self.canvas.configure(background=self.colors["grass"])
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        self._set_bounds(width, height)
        self._draw_map(width, height)
        self._draw_route()
        self._draw_obstacles()
        self._draw_signals()
        self._draw_pedestrians()
        self._draw_traffic()
        self._draw_lidar()
        collision = bool(self.environment.current_info.get("collision", False))
        ego_color = self.colors["vehicle_hit"] if collision else self.colors["ego"]
        self._draw_vehicle(self.environment.ego_vehicle, ego_color, 2.6)
        self.canvas.create_text(
            12, 12, anchor="nw",
            text=f"COLLISIONS: {self.environment.collision_count}",
            fill="#fff4e5", font=("Segoe UI", 12, "bold"),
        )
        avoiding = self.environment.current_info.get("avoiding")
        if avoiding:
            label = {"vehicle": "VEHICLE", "parked_car": "PARKED VEHICLE", "pedestrian": "PEDESTRIAN"}.get(avoiding, "OBSTACLE")
            self.canvas.create_text(
                width - 12, 12, anchor="ne", text=f"PASSING {label}",
                fill="#a9edc8", font=("Segoe UI", 12, "bold"),
            )
        if collision:
            self.canvas.create_rectangle(4, 4, width - 4, height - 4, outline="#ff6258", width=4)
            self.canvas.create_text(
                width / 2, 18, anchor="n", text="COLLISION — EPISODE TERMINATED",
                fill="#ff8a80", font=("Segoe UI", 14, "bold"),
            )

    def _set_bounds(self, width: int, height: int) -> None:
        urban_map = self.environment.urban_map
        positions = [np.asarray(road.points, dtype=float) for road in urban_map.roads]
        cloud = np.concatenate(positions)
        margin = max(16.0, max(road.width for road in urban_map.roads) * 2.0)
        low, high = cloud.min(axis=0) - margin, cloud.max(axis=0) + margin
        span = np.maximum(high - low, 1.0)
        scale = min((width - 32) / span[0], (height - 32) / span[1])
        center = 0.5 * (low + high)
        world_half = np.array([width / (2 * scale), height / (2 * scale)])
        low, high = center - world_half, center + world_half
        self._bounds = (float(low[0]), float(low[1]), float(high[0]), float(high[1]))

    def point(self, position) -> tuple[float, float]:
        x, y = float(position[0]), float(position[1])
        left, bottom, right, top = self._bounds
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        return ((x - left) * width / (right - left), height - (y - bottom) * height / (top - bottom))

    def _draw_map(self, width: int, height: int) -> None:
        for road in self.environment.urban_map.roads:
            points = np.asarray([self.point(p) for p in road.points])
            normal_offsets = []
            for start, end in zip(points, points[1:]):
                delta = end - start
                normal = np.array([-delta[1], delta[0]]) / max(float(np.linalg.norm(delta)), 1e-9)
                normal_offsets.append(normal)
            normals = np.asarray(normal_offsets + [normal_offsets[-1]])
            half_width_pixels = road.width * 0.5 * min(width / (self._bounds[2] - self._bounds[0]), height / (self._bounds[3] - self._bounds[1]))
            left = points + normals * half_width_pixels
            right = points - normals * half_width_pixels
            sidewalk_offset = 1.5 * self._pixels_per_meter()
            outer_left = points + normals * (half_width_pixels + sidewalk_offset)
            outer_right = points - normals * (half_width_pixels + sidewalk_offset)
            sidewalk = np.concatenate([outer_left, outer_right[::-1]])
            self.canvas.create_polygon(*sidewalk.reshape(-1).tolist(), fill=self.colors["sidewalk"], outline="")
            polygon = np.concatenate([left, right[::-1]])
            self.canvas.create_polygon(*polygon.reshape(-1).tolist(), fill=self.colors["road"], outline=self.colors["edge"], width=1)

            for lane_index in range(1, road.lanes):
                offset = -half_width_pixels + 2.0 * half_width_pixels * lane_index / road.lanes
                lane_points = points + normals * offset
                self.canvas.create_line(*lane_points.reshape(-1).tolist(), fill=self.colors["lane"], width=1, dash=(11, 9))

        for node in self.environment.urban_map.intersections:
            position = self.point(self.environment.urban_map.nodes[node])
            radius = 5 if node.startswith("rb_") or node.startswith("circle_") else 9
            self.canvas.create_oval(position[0] - radius, position[1] - radius, position[0] + radius, position[1] + radius,
                                    fill=self.colors["road"], outline="", tags="intersection")
        if any(road.kind == "roundabout" for road in self.environment.urban_map.roads):
            center = self.point((0.0, 0.0))
            scale = min(width / (self._bounds[2] - self._bounds[0]), height / (self._bounds[3] - self._bounds[1]))
            radius = 4.5 * scale
            self.canvas.create_oval(center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius,
                                    fill=self.colors["grass"], outline="#c6d3c4", width=2)

        self._draw_crosswalks()
        for node in self.environment.urban_map.stop_signs:
            x, y = self.point(self.environment.urban_map.nodes[node])
            self.canvas.create_text(x + 8, y - 10, text="STOP", fill="#ffdfcb", font=("Segoe UI", 7, "bold"))

        for node in self.environment.urban_map.traffic_lights:
            center = np.asarray(self.environment.urban_map.nodes[node], dtype=float)
            for road in self.environment.urban_map.roads:
                if node not in (road.start, road.end):
                    continue
                other = road.end if node == road.start else road.start
                direction = np.asarray(self.environment.urban_map.nodes[other], dtype=float) - center
                direction /= max(float(np.linalg.norm(direction)), 1e-9)
                normal = np.array([-direction[1], direction[0]])
                stop_center = center + direction * 2.8
                a = stop_center - normal * road.width * 0.48
                b = stop_center + normal * road.width * 0.48
                self.canvas.create_line(*self.point(a), *self.point(b), fill="#f5f2e9", width=2)

    def _draw_crosswalks(self) -> None:
        for crosswalk in self.environment.urban_map.crosswalks:
            center = np.asarray(crosswalk.center)
            along = np.array([math.cos(math.radians(crosswalk.angle)), math.sin(math.radians(crosswalk.angle))])
            across = np.array([-along[1], along[0]])
            for stripe in np.linspace(-crosswalk.width / 2.0, crosswalk.width / 2.0, 7):
                start = center + along * stripe - across * 1.5
                end = center + along * stripe + across * 1.5
                self.canvas.create_line(*self.point(start), *self.point(end), fill=self.colors["crosswalk"], width=3)

    def _draw_route(self) -> None:
        route = self.environment.ego_route
        if route is None or len(route.points) < 2:
            return
        points = [self.point(p) for p in route.points]
        self.canvas.create_line(*np.asarray(points).reshape(-1).tolist(), fill="#82d1bd", width=2, dash=(6, 5), arrow=tk.LAST)
        goal = self.point(self.environment.urban_map.nodes[self.environment.ego_goal])
        self.canvas.create_oval(goal[0] - 7, goal[1] - 7, goal[0] + 7, goal[1] + 7, outline="#a9edc8", width=2)
        self.canvas.create_text(goal[0], goal[1] - 12, text="DEST", fill="#d4f4dd", font=("Segoe UI", 8, "bold"))

    def _draw_obstacles(self) -> None:
        for obstacle in self.environment.static_obstacles:
            x, y = self.point((obstacle.x, obstacle.y))
            radius = max(4.0, obstacle.radius * self._pixels_per_meter())
            color = self.colors.get(obstacle.kind, self.colors["debris"])
            if obstacle.kind == "cones":
                self.canvas.create_polygon(x, y - radius, x - radius, y + radius, x + radius, y + radius, fill=color, outline="#ffe4c8")
            else:
                self.canvas.create_rectangle(x - radius * 1.4, y - radius * 0.7, x + radius * 1.4, y + radius * 0.7,
                                             fill=color, outline="#f9d9c4", width=1)
            self.canvas.create_text(x, y + radius + 7, text=obstacle.kind.replace("_", " "), fill="#f7d8be", font=("Segoe UI", 7))

    def _draw_signals(self) -> None:
        for light in self.environment.traffic_lights.values():
            x, y = self.point((light.x, light.y))
            phase = light.color
            color = {"green": "#65d681", "yellow": "#f5d45b", "red": "#ed665e"}[phase]
            self.canvas.create_rectangle(x - 5, y - 12, x + 5, y + 12, fill="#18201f", outline="#d3d6d1")
            self.canvas.create_oval(x - 3, y - 10, x + 3, y - 4, fill="#ed665e" if phase == "red" else "#6c514e", outline="")
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#f5d45b" if phase == "yellow" else "#625d48", outline="")
            self.canvas.create_oval(x - 3, y + 4, x + 3, y + 10, fill="#65d681" if phase == "green" else "#47604e", outline="")

    def _draw_pedestrians(self) -> None:
        for pedestrian in self.environment.pedestrians:
            x, y = self.point(pedestrian.position)
            radius = max(4, pedestrian.radius * self._pixels_per_meter())
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                    fill=self.colors["pedestrian"], outline="#fff8d0", width=1)
            self.canvas.create_line(x, y, x + 4, y - 5, fill="#27302b", width=2)

    def _draw_traffic(self) -> None:
        for npc in self.environment.traffic_vehicles:
            self._draw_vehicle(npc.vehicle, self.colors["npc"], 2.1)

    def _draw_vehicle(self, vehicle, color: str, length: float) -> None:
        forward = np.array([math.cos(vehicle.heading), math.sin(vehicle.heading)])
        side = np.array([-forward[1], forward[0]])
        center = np.array([vehicle.x, vehicle.y])
        shape = np.array([center + forward * length,
                          center - forward * length * 0.7 + side * length * 0.55,
                          center - forward * length * 0.7 - side * length * 0.55])
        pixels = np.asarray([self.point(p) for p in shape])
        self.canvas.create_polygon(*pixels.reshape(-1).tolist(), fill=color, outline="#fff4e5", width=2)
        nose = self.point(center + forward * length)
        self.canvas.create_oval(nose[0] - 2, nose[1] - 2, nose[0] + 2, nose[1] + 2, fill="#fff9ef", outline="")

    def _draw_lidar(self) -> None:
        if not self.environment.show_lidar:
            return
        origin = np.array([self.environment.ego_vehicle.x, self.environment.ego_vehicle.y])
        source = self.point(origin)
        for hit in self.environment.last_lidar_detections:
            end = self.point(hit["point"])
            if hit["kind"] == "max_range":
                self.canvas.create_line(*source, *end, fill="#688875", width=1, dash=(2, 4))
                continue
            color = self.colors.get(f"{hit['kind']}_hit", self.colors["road_edge"])
            self.canvas.create_line(*source, *end, fill="#99d783", width=1)
            self.canvas.create_oval(end[0] - 3, end[1] - 3, end[0] + 3, end[1] + 3, fill=color, outline="")

    def _pixels_per_meter(self) -> float:
        first, second = self.point((0.0, 0.0)), self.point((1.0, 0.0))
        return math.hypot(second[0] - first[0], second[1] - first[1])
