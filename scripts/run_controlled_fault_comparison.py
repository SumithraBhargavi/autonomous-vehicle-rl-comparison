"""Controlled Paired Experiment: Comparative Performance and Fault-Tolerance Analysis
Under Increasing LiDAR Noise and Beam Dropout Severity.

Algorithms evaluated: DQN, PPO, SAC, DDPG
Conditions: CLEAN, NOISE (10, 25, 50), DROPOUT (10, 25, 50)
Modes: RAW RL and RL + SAFETY SUPERVISOR
Methodology: Common Random Numbers (CRN) with pre-generated step-by-step fault schedules.
Execution: Multi-process parallel evaluation across 24 model-mode jobs.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import torch
from stable_baselines3 import DDPG, DQN, PPO, SAC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autonomous_rl.environment.urban_entities import Pedestrian, StaticObstacle
from autonomous_rl.environment.urban_environment import (
    URBAN_DQN_ACTIONS,
    UrbanDrivingEnv,
)
from autonomous_rl.inference import load_for_inference
from autonomous_rl.supervisor import UrbanNavigationSafetySupervisor
from scripts.urban_visual_demo import _prepare_presentation_actors

ALGORITHMS = ["dqn", "ppo", "sac", "ddpg"]
MODEL_SEEDS = [101, 202, 303]
MODEL_CLASSES = {"dqn": DQN, "ppo": PPO, "sac": SAC, "ddpg": DDPG}

CHECKPOINT_ROOT = ROOT / "models" / "urban_v3" / "runs" / "urban_v3_final_reward_fixed"
OUTPUT_DIR = ROOT / "results" / "urban_v3" / "controlled_fault_comparison"

NUM_SCENARIOS = 20
BASE_SCENARIO_SEEDS = [1000 + i for i in range(1, NUM_SCENARIOS + 1)]  # 1001..1020

FAULT_SPECS = [
    {"name": "CLEAN", "type": "clean", "severity": 0, "gaussian": 0.0, "dropout": 0.0},
    {"name": "NOISE_10", "type": "noise", "severity": 10, "gaussian": 0.10, "dropout": 0.0},
    {"name": "NOISE_25", "type": "noise", "severity": 25, "gaussian": 0.25, "dropout": 0.0},
    {"name": "NOISE_50", "type": "noise", "severity": 50, "gaussian": 0.50, "dropout": 0.0},
    {"name": "DROPOUT_10", "type": "dropout", "severity": 10, "gaussian": 0.0, "dropout": 0.10},
    {"name": "DROPOUT_25", "type": "dropout", "severity": 25, "gaussian": 0.0, "dropout": 0.25},
    {"name": "DROPOUT_50", "type": "dropout", "severity": 50, "gaussian": 0.0, "dropout": 0.50},
]

ALGO_COLORS = {
    "dqn": "#1f77b4",
    "ppo": "#2ca02c",
    "sac": "#ff7f0e",
    "ddpg": "#d62728",
}

ALGO_MARKERS = {
    "dqn": "o",
    "ppo": "s",
    "sac": "^",
    "ddpg": "D",
}


def setup_directories() -> dict[str, Path]:
    paths = {
        "root": OUTPUT_DIR,
        "raw": OUTPUT_DIR / "raw",
        "supervisor": OUTPUT_DIR / "supervisor",
        "figures": OUTPUT_DIR / "figures",
        "tables": OUTPUT_DIR / "tables",
        "logs": OUTPUT_DIR / "logs",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def build_scenario_manifest() -> list[dict[str, Any]]:
    manifest = []
    for idx, seed in enumerate(BASE_SCENARIO_SEEDS, 1):
        scen_id = f"SCEN_{idx:03d}"
        manifest.append({
            "scenario_id": scen_id,
            "scenario_seed": seed,
            "map_id": "residential",
            "route": "west_end->east_end",
            "traffic_seed": seed,
            "pedestrian_seed": seed,
            "obstacle_seed": seed,
            "vehicle_count": 3,
            "pedestrian_count": 1,
            "obstacle_count": 1,
            "initial_ego_x": 30.0,
            "initial_ego_y": 70.0,
            "initial_ego_heading": 0.0,
            "initial_ego_velocity": 2.5,
        })
    return manifest


def generate_fault_schedule(
    fault_spec: dict[str, Any],
    scenario_seed: int,
    num_beams: int = 32,
    max_steps: int = 400,
) -> tuple[dict[str, Any] | None, int]:
    if fault_spec["type"] == "clean":
        return None, 0

    fault_seed = int(50000 + scenario_seed * 100 + fault_spec["severity"] * 2 + (1 if fault_spec["type"] == "noise" else 2))
    rng = np.random.default_rng(fault_seed)

    schedule: dict[str, Any] = {}
    if fault_spec["gaussian"] > 0.0:
        std = float(fault_spec["gaussian"]) * 0.35
        schedule["noise"] = rng.normal(0.0, std, size=(max_steps, num_beams)).astype(np.float32)

    if fault_spec["dropout"] > 0.0:
        p = float(fault_spec["dropout"])
        schedule["dropout"] = (rng.random(size=(max_steps, num_beams)) >= p)

    return schedule, fault_seed


def make_eval_environment(algorithm: str, model_seed: int) -> UrbanDrivingEnv:
    return UrbanDrivingEnv(
        map_id="residential",
        algorithm=algorithm,
        seed=model_seed,
        num_vehicles=3,
        num_pedestrians=1,
        num_obstacles=1,
        traffic_density="low",
        gaussian_noise=0.0,
        beam_dropout=0.0,
        legacy_policy_compatibility=False,
    )


def run_controlled_episode(
    env: UrbanDrivingEnv,
    model: Any,
    algorithm: str,
    model_seed: int,
    scenario_info: dict[str, Any],
    fault_spec: dict[str, Any],
    fault_schedule: dict[str, Any] | None,
    fault_seed: int,
    mode: str,
    max_steps: int = 350,
) -> dict[str, Any]:
    options = {"start_node": "west_end", "goal_node": "east_end"}
    
    env.set_sensor_degradation(
        gaussian_noise=fault_spec["gaussian"],
        beam_dropout=fault_spec["dropout"],
    )
    env.set_fault_schedule(fault_schedule)

    obs, info = env.reset(seed=scenario_info["scenario_seed"], options=options)
    _prepare_presentation_actors(env)
    obs = env._get_observation()

    supervisor = UrbanNavigationSafetySupervisor(enabled=(mode == "supervisor"))
    supervisor.reset_episode()

    speeds: list[float] = []
    total_reward = 0.0
    steps = 0
    done = False

    had_obstacle_coll = False
    had_vehicle_coll = False
    had_pedestrian_viol = False
    emergency_brakes = 0

    while not done and steps < max_steps:
        steps += 1
        rl_action, _ = model.predict(obs, deterministic=True)

        if mode == "supervisor":
            final_action = supervisor.modify(rl_action, obs, env, algorithm)
        else:
            final_action = rl_action

        obs, rew, term, trunc, info = env.step(final_action)
        v = float(env.ego_vehicle.velocity)
        speeds.append(v)
        total_reward += float(rew)

        controls = info.get("applied_controls", (0.0, 0.0, 0.0))
        if controls[2] > 0.8:
            emergency_brakes += 1

        ego_pos = np.array([env.ego_vehicle.x, env.ego_vehicle.y])
        for obs_item in env.static_obstacles:
            if np.linalg.norm(ego_pos - [obs_item.x, obs_item.y]) <= obs_item.radius + 1.1:
                had_obstacle_coll = True
        for npc in env.traffic_vehicles:
            if float(np.linalg.norm(ego_pos - [npc.vehicle.x, npc.vehicle.y])) <= 2.4:
                had_vehicle_coll = True
        for ped in env.pedestrians:
            d_ped = float(np.linalg.norm(ego_pos - ped.position))
            if d_ped <= ped.radius + 0.9 or d_ped <= 2.5:
                had_pedestrian_viol = True

        done = term or trunc

    dest_pt = np.asarray(env.ego_route.points[-1], dtype=float)
    dist_to_dest = float(np.linalg.norm(dest_pt - [env.ego_vehicle.x, env.ego_vehicle.y]))

    route_prog = float(info.get("route_progress", 0.0))
    dest_comp = bool(info.get("route_complete", False))
    collision = bool(info.get("collision", False)) or env.collision_count > 0
    offroad = bool(info.get("offroad", False)) or env.offroad
    red_light_viol = env.traffic_light_violation_count > 0

    if collision and not (had_obstacle_coll or had_vehicle_coll or had_pedestrian_viol):
        had_obstacle_coll = True

    interv_dict = supervisor.interventions.to_dict()

    record: dict[str, Any] = {
        "algorithm": algorithm,
        "model_seed": model_seed,
        "scenario_id": scenario_info["scenario_id"],
        "scenario_seed": scenario_info["scenario_seed"],
        "map": scenario_info["map_id"],
        "route": scenario_info["route"],
        "mode": mode,
        "fault_type": fault_spec["type"],
        "fault_severity": fault_spec["severity"],
        "traffic_seed": scenario_info["traffic_seed"],
        "vehicle_count": scenario_info["vehicle_count"],
        "pedestrian_count": scenario_info["pedestrian_count"],
        "obstacle_count": scenario_info["obstacle_count"],
        "fault_seed": fault_seed,
        "completion": float(dest_comp),
        "route_progress": route_prog,
        "average_speed": float(np.mean(speeds)) if speeds else 0.0,
        "maximum_speed": float(np.max(speeds)) if speeds else 0.0,
        "episode_reward": total_reward,
        "episode_length": steps,
        "final_distance_to_goal": dist_to_dest,
        "collision": collision,
        "offroad": offroad,
        "red_light_violation": red_light_viol,
        "pedestrian_violation": had_pedestrian_viol,
        "obstacle_collision": had_obstacle_coll,
        "vehicle_collision": had_vehicle_coll,
        "emergency_braking": emergency_brakes,
    }

    if mode == "supervisor":
        record.update({
            "rl_actions_proposed": interv_dict["total_steps"],
            "rl_actions_accepted": interv_dict["rl_accepted_steps"],
            "supervisor_interventions": interv_dict["total_interventions"],
            "intervention_rate": interv_dict["intervention_rate"],
            "rl_acceptance_rate": float(interv_dict["rl_accepted_steps"]) / max(1, interv_dict["total_steps"]),
            "navigation_corrections": interv_dict["nav_corrections"],
            "road_safety_corrections": interv_dict["road_safety_corrections"],
            "red_light_interventions": interv_dict["red_light_interventions"],
            "pedestrian_interventions": interv_dict["pedestrian_interventions"],
            "obstacle_interventions": interv_dict["obstacle_interventions"],
            "traffic_vehicle_interventions": interv_dict["traffic_vehicle_interventions"],
            "stuck_recovery_interventions": interv_dict["stuck_recovery_interventions"],
            "emergency_braking_interventions": interv_dict["emergency_braking_interventions"],
        })
    else:
        record.update({
            "rl_actions_proposed": steps,
            "rl_actions_accepted": steps,
            "supervisor_interventions": 0,
            "intervention_rate": 0.0,
            "rl_acceptance_rate": 1.0,
            "navigation_corrections": 0,
            "road_safety_corrections": 0,
            "red_light_interventions": 0,
            "pedestrian_interventions": 0,
            "obstacle_interventions": 0,
            "traffic_vehicle_interventions": 0,
            "stuck_recovery_interventions": 0,
            "emergency_braking_interventions": 0,
        })

    return record


def execute_model_job(job_args: tuple[str, str, int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    mode, algo, seed, manifest = job_args
    ckpt_path = CHECKPOINT_ROOT / algo / f"seed_{seed}" / "model_final.zip"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    env = make_eval_environment(algo, seed)
    job_records = []
    try:
        model, _ = load_for_inference(MODEL_CLASSES[algo], ckpt_path, env, device="cpu", seed=seed)
        for scen in manifest:
            scen_seed = scen["scenario_seed"]
            for spec in FAULT_SPECS:
                sched, fseed = generate_fault_schedule(spec, scen_seed, num_beams=32, max_steps=400)
                rec = run_controlled_episode(
                    env=env,
                    model=model,
                    algorithm=algo,
                    model_seed=seed,
                    scenario_info=scen,
                    fault_spec=spec,
                    fault_schedule=sched,
                    fault_seed=fseed,
                    mode=mode,
                    max_steps=350,
                )
                job_records.append(rec)
    finally:
        env.close()

    return job_records


def compute_pairwise_stats(
    diffs: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    n = len(diffs)
    if n == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "wilcoxon_w": None,
            "wilcoxon_p": None,
        }

    mean_val = float(np.mean(diffs))
    median_val = float(np.median(diffs))
    std_val = float(np.std(diffs, ddof=1)) if n > 1 else 0.0

    # Bootstrap CI
    rng = np.random.default_rng(42)
    boot_means = [float(np.mean(rng.choice(diffs, size=n, replace=True))) for _ in range(n_boot)]
    ci_lower = float(np.percentile(boot_means, 100 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_means, 100 * (1.0 - alpha / 2.0)))

    # Wilcoxon signed-rank test
    w_stat, p_val = None, None
    if n >= 5 and np.any(diffs != 0.0):
        try:
            res = stats.wilcoxon(diffs, alternative="two-sided")
            w_stat = float(res.statistic)
            p_val = float(res.pvalue)
        except Exception:
            w_stat, p_val = None, None

    return {
        "n": n,
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "wilcoxon_w": w_stat,
        "wilcoxon_p": p_val,
    }


def main():
    paths = setup_directories()
    log_file = paths["logs"] / "controlled_execution.log"

    def log(msg: str):
        print(msg, flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

    log("=" * 80)
    log("CONTROLLED PAIRED EXPERIMENT: PARALLEL EXECUTION (16 CORES)")
    log("=" * 80)

    manifest = build_scenario_manifest()
    manifest_csv = paths["root"] / "scenario_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)
    log(f"Generated scenario manifest with {len(manifest)} scenarios: {manifest_csv}")

    # Build 24 parallel job specifications
    jobs = []
    for mode in ["raw", "supervisor"]:
        for algo in ALGORITHMS:
            for seed in MODEL_SEEDS:
                jobs.append((mode, algo, seed, manifest))

    log(f"Constructed {len(jobs)} evaluation jobs across 2 modes x 4 algorithms x 3 seeds.")
    log(f"Launching parallel ProcessPoolExecutor with 8 workers...")

    all_episode_records: list[dict[str, Any]] = []
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(execute_model_job, job): job for job in jobs}
        completed_count = 0
        for future in as_completed(futures):
            job_mode, job_algo, job_seed, _ = futures[future]
            try:
                records = future.result()
                all_episode_records.extend(records)
                completed_count += 1
                log(f"  [{completed_count:2d}/{len(jobs)}] Finished {job_mode.upper()} {job_algo.upper():4s} seed {job_seed} ({len(records)} episodes).")
            except Exception as e:
                log(f"  ERROR in job ({job_mode}, {job_algo}, {job_seed}): {e}")
                raise e

    t_end = time.time()
    log(f"All 24 jobs completed in {t_end - t_start:.1f} s. Total records: {len(all_episode_records)}.")

    # 5. WRITE CONTROLLED PAIRED EPISODE RESULTS CSV
    episodes_csv = paths["root"] / "controlled_paired_episode_results.csv"
    with episodes_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_episode_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_episode_records)
    log(f"\nWrote full episode dataset ({len(all_episode_records)} rows): {episodes_csv}")

    raw_recs = [r for r in all_episode_records if r["mode"] == "raw"]
    sup_recs = [r for r in all_episode_records if r["mode"] == "supervisor"]

    with (paths["raw"] / "controlled_raw_episode_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_recs[0].keys()))
        writer.writeheader()
        writer.writerows(raw_recs)

    with (paths["supervisor"] / "controlled_supervisor_episode_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sup_recs[0].keys()))
        writer.writeheader()
        writer.writerows(sup_recs)

    # 6. COMPUTE CONTROLLED PAIRED SUMMARY CSV
    summary_rows = []
    for mode in ["raw", "supervisor"]:
        for algo in ALGORITHMS:
            for spec in FAULT_SPECS:
                ftype, fsev = spec["type"], spec["severity"]
                subset = [
                    r for r in all_episode_records
                    if r["mode"] == mode and r["algorithm"] == algo and r["fault_type"] == ftype and r["fault_severity"] == fsev
                ]
                progs = [r["route_progress"] for r in subset]
                comps = [r["completion"] for r in subset]
                rews = [r["episode_reward"] for r in subset]
                speeds = [r["average_speed"] for r in subset]
                colls = [float(r["collision"]) for r in subset]
                offroads = [float(r["offroad"]) for r in subset]
                accepts = [r["rl_acceptance_rate"] for r in subset]
                intervs = [r["intervention_rate"] for r in subset]

                summary_rows.append({
                    "mode": mode,
                    "algorithm": algo,
                    "fault_type": ftype,
                    "fault_severity": fsev,
                    "n_episodes": len(subset),
                    "route_progress_mean": float(np.mean(progs)),
                    "route_progress_std": float(np.std(progs, ddof=1)),
                    "completion_rate_mean": float(np.mean(comps)),
                    "completion_rate_std": float(np.std(comps, ddof=1)),
                    "episode_reward_mean": float(np.mean(rews)),
                    "episode_reward_std": float(np.std(rews, ddof=1)),
                    "average_speed_mean": float(np.mean(speeds)),
                    "average_speed_std": float(np.std(speeds, ddof=1)),
                    "collision_rate": float(np.mean(colls)),
                    "offroad_rate": float(np.mean(offroads)),
                    "rl_acceptance_rate": float(np.mean(accepts)),
                    "intervention_rate": float(np.mean(intervs)),
                })

    summary_csv = paths["root"] / "controlled_paired_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    log(f"Wrote summary table ({len(summary_rows)} rows): {summary_csv}")

    # 7. COMPUTE FAULT DEGRADATION BY ALGORITHM
    clean_lookup = {
        (r["mode"], r["algorithm"], r["model_seed"], r["scenario_id"]): r
        for r in all_episode_records
        if r["fault_type"] == "clean"
    }

    degradation_rows = []
    for r in all_episode_records:
        if r["fault_type"] == "clean":
            continue
        key = (r["mode"], r["algorithm"], r["model_seed"], r["scenario_id"])
        clean_r = clean_lookup[key]

        c_prog = clean_r["route_progress"]
        f_prog = r["route_progress"]
        abs_deg_prog = c_prog - f_prog
        pp_change_prog = (c_prog - f_prog) * 100.0
        rel_deg_prog = ((c_prog - f_prog) / abs(c_prog) * 100.0) if abs(c_prog) > 1e-6 else "NA"

        c_comp = clean_r["completion"]
        f_comp = r["completion"]
        abs_deg_comp = c_comp - f_comp
        pp_change_comp = (c_comp - f_comp) * 100.0
        rel_deg_comp = ((c_comp - f_comp) / abs(c_comp) * 100.0) if abs(c_comp) > 1e-6 else "NA"

        c_rew = clean_r["episode_reward"]
        f_rew = r["episode_reward"]
        abs_deg_rew = c_rew - f_rew
        rel_deg_rew = ((c_rew - f_rew) / abs(c_rew) * 100.0) if abs(c_rew) > 1e-6 else "NA"

        degradation_rows.append({
            "mode": r["mode"],
            "algorithm": r["algorithm"],
            "model_seed": r["model_seed"],
            "scenario_id": r["scenario_id"],
            "fault_type": r["fault_type"],
            "fault_severity": r["fault_severity"],
            "clean_route_progress": c_prog,
            "faulted_route_progress": f_prog,
            "abs_deg_route_progress": abs_deg_prog,
            "pp_change_route_progress": pp_change_prog,
            "rel_deg_route_progress_pct": rel_deg_prog,
            "clean_completion": c_comp,
            "faulted_completion": f_comp,
            "abs_deg_completion": abs_deg_comp,
            "pp_change_completion": pp_change_comp,
            "rel_deg_completion_pct": rel_deg_comp,
            "clean_reward": c_rew,
            "faulted_reward": f_rew,
            "abs_deg_reward": abs_deg_rew,
            "rel_deg_reward_pct": rel_deg_rew,
        })

    degradation_csv = paths["root"] / "fault_degradation_by_algorithm.csv"
    with degradation_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(degradation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(degradation_rows)
    log(f"Wrote fault degradation dataset ({len(degradation_rows)} rows): {degradation_csv}")

    # 8. COMPUTE PAIRWISE ALGORITHM COMPARISONS & STATISTICAL TESTING
    pairwise_rows = []
    stat_rows = []

    algo_pairs = [
        ("dqn", "ppo"),
        ("dqn", "sac"),
        ("dqn", "ddpg"),
        ("ppo", "sac"),
        ("ppo", "ddpg"),
        ("sac", "ddpg"),
    ]

    record_index = {
        (r["mode"], r["algorithm"], r["model_seed"], r["scenario_id"], r["fault_type"], r["fault_severity"]): r
        for r in all_episode_records
    }

    metrics_to_compare = ["route_progress", "completion", "episode_reward"]

    for mode in ["raw", "supervisor"]:
        for spec in FAULT_SPECS:
            ftype, fsev = spec["type"], spec["severity"]
            for a1, a2 in algo_pairs:
                for metric in metrics_to_compare:
                    diffs = []
                    for seed in MODEL_SEEDS:
                        for scen in manifest:
                            scen_id = scen["scenario_id"]
                            k1 = (mode, a1, seed, scen_id, ftype, fsev)
                            k2 = (mode, a2, seed, scen_id, ftype, fsev)
                            if k1 in record_index and k2 in record_index:
                                v1 = record_index[k1][metric]
                                v2 = record_index[k2][metric]
                                diffs.append(v1 - v2)

                    diff_arr = np.array(diffs, dtype=float)
                    stats_res = compute_pairwise_stats(diff_arr)

                    pairwise_rows.append({
                        "mode": mode,
                        "algorithm_1": a1,
                        "algorithm_2": a2,
                        "fault_type": ftype,
                        "fault_severity": fsev,
                        "metric": metric,
                        "sample_size": stats_res["n"],
                        "mean_paired_difference": stats_res["mean"],
                        "median_paired_difference": stats_res["median"],
                        "std_paired_difference": stats_res["std"],
                        "ci_95_lower": stats_res["ci_lower"],
                        "ci_95_upper": stats_res["ci_upper"],
                    })

                    stat_rows.append({
                        "mode": mode,
                        "algorithm_1": a1,
                        "algorithm_2": a2,
                        "fault_type": ftype,
                        "fault_severity": fsev,
                        "metric": metric,
                        "sample_size": stats_res["n"],
                        "mean_diff": stats_res["mean"],
                        "median_diff": stats_res["median"],
                        "ci_95_lower": stats_res["ci_lower"],
                        "ci_95_upper": stats_res["ci_upper"],
                        "wilcoxon_w": stats_res["wilcoxon_w"] if stats_res["wilcoxon_w"] is not None else "NA",
                        "wilcoxon_p": stats_res["wilcoxon_p"] if stats_res["wilcoxon_p"] is not None else "NA",
                        "statistically_significant_005": bool(stats_res["wilcoxon_p"] is not None and stats_res["wilcoxon_p"] < 0.05),
                    })

    pairwise_csv = paths["root"] / "pairwise_algorithm_comparison.csv"
    with pairwise_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairwise_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pairwise_rows)
    log(f"Wrote pairwise algorithm comparison table ({len(pairwise_rows)} rows): {pairwise_csv}")

    stats_csv = paths["root"] / "statistical_comparison.csv"
    with stats_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stat_rows)
    log(f"Wrote statistical testing results table ({len(stat_rows)} rows): {stats_csv}")

    # 9. GENERATE PUBLICATION FIGURES
    generate_figures(summary_rows, degradation_rows, paths["figures"])
    log("Generated all required publication figures.")

    # 10. GENERATE LATEX ANALYSIS TABLES
    generate_latex_tables(summary_rows, pairwise_rows, paths["tables"])
    log("Generated editable LaTeX tables.")

    log("\n" + "=" * 80)
    log("CONTROLLED COMPARISON EXECUTION COMPLETED SUCCESSFULLY!")
    log("=" * 80)


def generate_figures(summary_rows: list[dict[str, Any]], degradation_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8

    def get_series(mode: str, algo: str, ftype: str, metric: str):
        sevs = [0, 10, 25, 50]
        means, stds = [], []
        for s in sevs:
            target_type = "clean" if s == 0 else ftype
            row = next(
                r for r in summary_rows
                if r["mode"] == mode and r["algorithm"] == algo and r["fault_type"] == target_type and r["fault_severity"] == s
            )
            means.append(row[f"{metric}_mean"])
            stds.append(row[f"{metric}_std"])
        return sevs, np.array(means), np.array(stds)

    for mode in ["raw", "supervisor"]:
        prefix = "RAW_" if mode == "raw" else "SUP_"
        mode_label = "RAW RL" if mode == "raw" else "RL + Safety Supervisor"

        # FIGURE 1: Route progress vs Gaussian noise severity
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        for algo in ALGORITHMS:
            x, y, s = get_series(mode, algo, "noise", "route_progress")
            ax.plot(x, y * 100.0, marker=ALGO_MARKERS[algo], color=ALGO_COLORS[algo], label=algo.upper(), linewidth=2, markersize=7)
            ax.fill_between(x, (y - s) * 100.0, (y + s) * 100.0, color=ALGO_COLORS[algo], alpha=0.15)
        ax.set_title(f"{mode_label}: Route Progress vs. Gaussian LiDAR Noise Severity", fontsize=11, fontweight="bold")
        ax.set_xlabel("Noise Severity (0 = Clean, 10 = 0.10, 25 = 0.25, 50 = 0.50)", fontsize=10)
        ax.set_ylabel("Mean Route Progress (%)", fontsize=10)
        ax.set_xticks([0, 10, 25, 50])
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{prefix}01_route_progress_vs_noise.png")
        plt.close(fig)

        # FIGURE 2: Completion rate vs Gaussian noise severity
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        for algo in ALGORITHMS:
            x, y, s = get_series(mode, algo, "noise", "completion_rate")
            ax.plot(x, y * 100.0, marker=ALGO_MARKERS[algo], color=ALGO_COLORS[algo], label=algo.upper(), linewidth=2, markersize=7)
        ax.set_title(f"{mode_label}: Destination Completion vs. Gaussian LiDAR Noise Severity", fontsize=11, fontweight="bold")
        ax.set_xlabel("Noise Severity (0 = Clean, 10 = 0.10, 25 = 0.25, 50 = 0.50)", fontsize=10)
        ax.set_ylabel("Destination Completion Rate (%)", fontsize=10)
        ax.set_xticks([0, 10, 25, 50])
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{prefix}02_completion_vs_noise.png")
        plt.close(fig)

        # FIGURE 3: Route progress vs beam dropout severity
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        for algo in ALGORITHMS:
            x, y, s = get_series(mode, algo, "dropout", "route_progress")
            ax.plot(x, y * 100.0, marker=ALGO_MARKERS[algo], color=ALGO_COLORS[algo], label=algo.upper(), linewidth=2, markersize=7)
            ax.fill_between(x, (y - s) * 100.0, (y + s) * 100.0, color=ALGO_COLORS[algo], alpha=0.15)
        ax.set_title(f"{mode_label}: Route Progress vs. Beam Dropout Severity", fontsize=11, fontweight="bold")
        ax.set_xlabel("Dropout Severity (0 = Clean, 10 = 10%, 25 = 25%, 50 = 50%)", fontsize=10)
        ax.set_ylabel("Mean Route Progress (%)", fontsize=10)
        ax.set_xticks([0, 10, 25, 50])
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{prefix}03_route_progress_vs_dropout.png")
        plt.close(fig)

        # FIGURE 4: Completion rate vs beam dropout severity
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        for algo in ALGORITHMS:
            x, y, s = get_series(mode, algo, "dropout", "completion_rate")
            ax.plot(x, y * 100.0, marker=ALGO_MARKERS[algo], color=ALGO_COLORS[algo], label=algo.upper(), linewidth=2, markersize=7)
        ax.set_title(f"{mode_label}: Destination Completion vs. Beam Dropout Severity", fontsize=11, fontweight="bold")
        ax.set_xlabel("Dropout Severity (0 = Clean, 10 = 10%, 25 = 25%, 50 = 50%)", fontsize=10)
        ax.set_ylabel("Destination Completion Rate (%)", fontsize=10)
        ax.set_xticks([0, 10, 25, 50])
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{prefix}04_completion_vs_dropout.png")
        plt.close(fig)

        # FIGURE 5: Relative Degradation vs Gaussian noise severity
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        sevs = [10, 25, 50]
        for algo in ALGORITHMS:
            deg_vals = []
            for s in sevs:
                sub = [
                    r for r in degradation_rows
                    if r["mode"] == mode and r["algorithm"] == algo and r["fault_type"] == "noise" and r["fault_severity"] == s
                ]
                mean_deg = np.mean([float(r["pp_change_route_progress"]) for r in sub])
                deg_vals.append(mean_deg)
            ax.plot(sevs, deg_vals, marker=ALGO_MARKERS[algo], color=ALGO_COLORS[algo], label=algo.upper(), linewidth=2, markersize=7)
        ax.set_title(f"{mode_label}: Route Progress Degradation vs. Gaussian Noise", fontsize=11, fontweight="bold")
        ax.set_xlabel("Noise Severity", fontsize=10)
        ax.set_ylabel("Mean Degradation (Percentage-Point Loss)", fontsize=10)
        ax.set_xticks(sevs)
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{prefix}05_relative_degradation_noise.png")
        plt.close(fig)

        # FIGURE 6: Relative Degradation vs Beam Dropout severity
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        for algo in ALGORITHMS:
            deg_vals = []
            for s in sevs:
                sub = [
                    r for r in degradation_rows
                    if r["mode"] == mode and r["algorithm"] == algo and r["fault_type"] == "dropout" and r["fault_severity"] == s
                ]
                mean_deg = np.mean([float(r["pp_change_route_progress"]) for r in sub])
                deg_vals.append(mean_deg)
            ax.plot(sevs, deg_vals, marker=ALGO_MARKERS[algo], color=ALGO_COLORS[algo], label=algo.upper(), linewidth=2, markersize=7)
        ax.set_title(f"{mode_label}: Route Progress Degradation vs. Beam Dropout", fontsize=11, fontweight="bold")
        ax.set_xlabel("Dropout Severity", fontsize=10)
        ax.set_ylabel("Mean Degradation (Percentage-Point Loss)", fontsize=10)
        ax.set_xticks(sevs)
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{prefix}06_relative_degradation_dropout.png")
        plt.close(fig)


def generate_latex_tables(summary_rows: list[dict[str, Any]], pairwise_rows: list[dict[str, Any]], table_dir: Path) -> None:
    for mode in ["raw", "supervisor"]:
        prefix = "raw" if mode == "raw" else "supervisor"
        mode_label = "RAW RL" if mode == "raw" else "RL + Safety Supervisor"

        # Table A: Route Progress Noise Table
        tex = [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{mode_label}: Route Progress and Degradation Across Gaussian LiDAR Noise Severities}}",
            rf"\label{{tab:{prefix}_noise_severity}}",
            r"\small",
            r"\begin{tabular}{|l|c|c|c|c|c|c|c|}",
            r"\hline",
            r"\textbf{Algorithm} & \textbf{Clean} & \textbf{Noise 10} & \textbf{$\Delta$ PP} & \textbf{Noise 25} & \textbf{$\Delta$ PP} & \textbf{Noise 50} & \textbf{$\Delta$ PP} \\",
            r"\hline",
        ]
        for algo in ALGORITHMS:
            def get_prog(s):
                target_type = "clean" if s == 0 else "noise"
                row = next(r for r in summary_rows if r["mode"] == mode and r["algorithm"] == algo and r["fault_type"] == target_type and r["fault_severity"] == s)
                return row["route_progress_mean"] * 100.0

            c = get_prog(0)
            n10 = get_prog(10)
            n25 = get_prog(25)
            n50 = get_prog(50)
            d10 = c - n10
            d25 = c - n25
            d50 = c - n50
            tex.append(rf"\textbf{{{algo.upper()}}} & {c:.1f}\% & {n10:.1f}\% & {d10:+.1f} & {n25:.1f}\% & {d25:+.1f} & {n50:.1f}\% & {d50:+.1f} \\")
        tex.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
        (table_dir / f"{prefix}_table_a_noise_severity.tex").write_text("\n".join(tex), encoding="utf-8")

        # Table B: Dropout Severity Comparison
        tex_b = [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{mode_label}: Route Progress and Degradation Across LiDAR Beam Dropout Severities}}",
            rf"\label{{tab:{prefix}_dropout_severity}}",
            r"\small",
            r"\begin{tabular}{|l|c|c|c|c|c|c|c|}",
            r"\hline",
            r"\textbf{Algorithm} & \textbf{Clean} & \textbf{Drop 10} & \textbf{$\Delta$ PP} & \textbf{Drop 25} & \textbf{$\Delta$ PP} & \textbf{Drop 50} & \textbf{$\Delta$ PP} \\",
            r"\hline",
        ]
        for algo in ALGORITHMS:
            def get_prog_drop(s):
                target_type = "clean" if s == 0 else "dropout"
                row = next(r for r in summary_rows if r["mode"] == mode and r["algorithm"] == algo and r["fault_type"] == target_type and r["fault_severity"] == s)
                return row["route_progress_mean"] * 100.0

            c = get_prog_drop(0)
            d10 = get_prog_drop(10)
            d25 = get_prog_drop(25)
            d50 = get_prog_drop(50)
            dd10 = c - d10
            dd25 = c - d25
            dd50 = c - d50
            tex_b.append(rf"\textbf{{{algo.upper()}}} & {c:.1f}\% & {d10:.1f}\% & {dd10:+.1f} & {d25:.1f}\% & {dd25:+.1f} & {d50:.1f}\% & {dd50:+.1f} \\")
        tex_b.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
        (table_dir / f"{prefix}_table_b_dropout_severity.tex").write_text("\n".join(tex_b), encoding="utf-8")


if __name__ == "__main__":
    main()
