from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autonomous_rl.environment.urban_environment import UrbanDrivingEnv, URBAN_OBSERVATION_VERSION
from autonomous_rl.inference import load_for_inference
from scripts.train_urban_models import (
    ALGORITHMS, EVALUATION_METRIC_FIELDS, MODEL_CLASSES, append_csv_row,
    sha256_file,
)

MAPS = ("small_city_block", "complex_intersections", "residential")
SEEDS = (101, 202, 303)
CONDITIONS = {
    "clean": (0.0, 0.0),
    "noise": (0.2, 0.0),
    "dropout": (0.0, 0.2),
    "combined": (0.2, 0.2),
}
COMMON_TRAFFIC = {"vehicles": 3, "pedestrians": 2, "obstacles": 1, "traffic": "medium", "road_condition": "NORMAL"}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_evaluation_matrix(model_root: Path, results_dir: Path, run_id: str) -> dict:
    results_path = results_dir / "evaluation_metrics.csv"
    expected = [(algorithm, model_seed) for algorithm in ALGORITHMS for model_seed in SEEDS]
    available = []
    missing = []
    for algorithm, model_seed in expected:
        directory = model_root / algorithm / f"seed_{model_seed}"
        checkpoint = directory / "model_best.zip"
        if not checkpoint.is_file():
            checkpoint = directory / "model_final.zip"
        config_path = directory / "training_config.json"
        if checkpoint.is_file() and config_path.is_file():
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            if metadata.get("observation_contract_version") == URBAN_OBSERVATION_VERSION:
                available.append((algorithm, model_seed, checkpoint))
                continue
        missing.append({"algorithm": algorithm, "seed": model_seed, "checkpoint": str(checkpoint)})

    total_episodes = len(available) * len(MAPS) * len(SEEDS) * len(CONDITIONS)
    status = {
        "run_id": run_id, "phase": "held_out", "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(), "expected_models": len(expected),
        "available_models": len(available), "missing_models": missing,
        "expected_episodes_for_available_models": total_episodes, "completed_episodes": 0,
        "maps": MAPS, "model_seeds": SEEDS, "evaluation_seeds": SEEDS,
        "conditions": {name: {"sensor_noise": values[0], "beam_dropout": values[1]} for name, values in CONDITIONS.items()},
    }
    status_path = results_dir / "matrix_evaluation_status.json"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    for algorithm, model_seed, checkpoint in available:
        checkpoint_hash = sha256_file(checkpoint)
        for map_id in MAPS:
            for condition, (noise, dropout) in CONDITIONS.items():
                for evaluation_seed in SEEDS:
                    scenario = dict(COMMON_TRAFFIC)
                    env = UrbanDrivingEnv(
                        map_id=map_id, algorithm=algorithm, seed=evaluation_seed,
                        num_vehicles=scenario["vehicles"], num_pedestrians=scenario["pedestrians"],
                        num_obstacles=scenario["obstacles"], traffic_density=scenario["traffic"],
                        gaussian_noise=noise, beam_dropout=dropout,
                    )
                    try:
                        model, load_mode = load_for_inference(
                            MODEL_CLASSES[algorithm], checkpoint, env, device="auto", seed=model_seed,
                        )
                        if model.observation_space != env.observation_space or model.action_space != env.action_space:
                            raise ValueError("Checkpoint observation/action spaces do not match urban_v3")
                        observation, _ = env.reset(seed=evaluation_seed)
                        rewards, speeds = [], []
                        peak_progress = 0.0
                        destination = collision = offroad = False
                        acceleration = coasting = braking = override_count = 0
                        terminal_reason = "episode_limit"
                        for _ in range(env.max_steps):
                            action, _ = model.predict(observation, deterministic=True)
                            observation, reward, terminated, truncated, info = env.step(action)
                            rewards.append(float(reward))
                            speed = float(info.get("speed", 0.0))
                            speeds.append(speed)
                            peak_progress = max(peak_progress, float(info.get("route_progress", 0.0)))
                            destination = destination or bool(info.get("route_complete", False))
                            collision = collision or bool(info.get("collision", False))
                            offroad = offroad or bool(info.get("offroad", False))
                            controls = info.get("applied_controls", ())
                            throttle, brake = (float(controls[1]), float(controls[2])) if len(controls) >= 3 else (0.0, 0.0)
                            if throttle > 1e-6:
                                acceleration += 1
                            elif brake > 1e-6:
                                braking += 1
                            else:
                                coasting += 1
                            override_count += int(bool(info.get("safety_overrides", ())))
                            if terminated or truncated:
                                terminal_reason = (
                                    "collision" if collision else "offroad" if offroad
                                    else "destination" if destination
                                    else "overshoot" if info.get("destination_overshoot") else "episode_limit"
                                )
                                break
                        count = max(1, len(speeds))
                        append_csv_row(results_path, EVALUATION_METRIC_FIELDS, {
                            "algorithm": algorithm, "model_seed": model_seed, "evaluation_seed": evaluation_seed,
                            "scenario": condition, "map": map_id, "sensor_noise": noise, "beam_dropout": dropout,
                            "episode": 1, "reward": math.fsum(rewards), "episode_length": len(rewards),
                            "route_progress": 100.0 * peak_progress, "destination_completed": int(destination),
                            "collision": int(collision), "off_road": int(offroad),
                            "average_speed": statistics.fmean(speeds) if speeds else 0.0,
                            "maximum_speed": max(speeds, default=0.0), "safety_override_count": override_count,
                            "braking_fraction": braking / count, "coast_fraction": coasting / count,
                            "acceleration_fraction": acceleration / count, "evaluation_phase": "held_out",
                            "run_id": run_id, "timestep": int(model.num_timesteps),
                        })
                        status["completed_episodes"] += 1
                        status["last_episode"] = {
                            "algorithm": algorithm, "model_seed": model_seed, "map": map_id,
                            "condition": condition, "evaluation_seed": evaluation_seed,
                            "terminal_reason": terminal_reason, "load_mode": load_mode,
                            "checkpoint_sha256": checkpoint_hash,
                        }
                        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    finally:
                        env.close()
    status["status"] = "completed" if not missing and status["completed_episodes"] == total_episodes else "incomplete"
    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def mean_sd(rows: list[dict], column: str) -> tuple[float | None, float | None]:
    if not rows:
        return None, None
    values = [float(row[column]) for row in rows]
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def write_summary_and_plots(results_dir: Path, run_id: str) -> None:
    heldout = [row for row in read_csv(results_dir / "evaluation_metrics.csv")
               if row.get("evaluation_phase") == "held_out"]
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in heldout:
        grouped[(row["algorithm"], row["scenario"])].append(row)

    metric_sources = {
        "completion_rate": "destination_completed", "collision_rate": "collision",
        "offroad_rate": "off_road", "route_progress": "route_progress", "reward": "reward",
        "episode_length": "episode_length", "average_speed": "average_speed",
        "safety_override": "safety_override_count",
    }
    summary_fields = ["algorithm", "condition"] + [
        f"{name}_{stat}" for name in metric_sources for stat in ("mean", "std", "min", "max")
    ]
    summary_rows = []
    for algorithm in ALGORITHMS:
        for condition in CONDITIONS:
            rows = grouped.get((algorithm, condition), [])
            summary = {"algorithm": algorithm, "condition": condition, "episodes": len(rows),
                       "status": "complete" if rows else "incomplete"}
            for metric, source in metric_sources.items():
                average, deviation = mean_sd(rows, source)
                summary[f"{metric}_mean"] = "" if average is None else average
                summary[f"{metric}_std"] = "" if deviation is None else deviation
                values = [float(row[source]) for row in rows]
                summary[f"{metric}_min"] = min(values) if values else ""
                summary[f"{metric}_max"] = max(values) if values else ""
            summary_rows.append(summary)
    summary_fields += ["episodes", "status"]
    summary_path = results_dir / "model_comparison_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader(); writer.writerows(summary_rows); handle.flush()

    clean = {algorithm: grouped.get((algorithm, "clean"), []) for algorithm in ALGORITHMS}
    robustness = []
    for algorithm in ALGORITHMS:
        base = clean[algorithm]
        base_completion = mean_sd(base, "destination_completed")[0]
        base_collision = mean_sd(base, "collision")[0]
        base_offroad = mean_sd(base, "off_road")[0]
        base_progress = mean_sd(base, "route_progress")[0]
        base_reward = mean_sd(base, "reward")[0]
        for condition in ("noise", "dropout", "combined"):
            rows = grouped.get((algorithm, condition), [])
            degraded = {
                "completion": mean_sd(rows, "destination_completed")[0],
                "collision": mean_sd(rows, "collision")[0],
                "offroad": mean_sd(rows, "off_road")[0],
                "progress": mean_sd(rows, "route_progress")[0],
                "reward": mean_sd(rows, "reward")[0],
            }
            def loss(reference, value):
                return "" if reference is None or value is None or reference == 0 else 100.0 * (reference - value) / abs(reference)
            robustness.append({
                "algorithm": algorithm, "condition": condition,
                "completion_degradation_pct": loss(base_completion, degraded["completion"]),
                "collision_change_percentage_points": "" if base_collision is None or degraded["collision"] is None else 100.0 * (degraded["collision"] - base_collision),
                "offroad_change_percentage_points": "" if base_offroad is None or degraded["offroad"] is None else 100.0 * (degraded["offroad"] - base_offroad),
                "route_progress_degradation_pct": loss(base_progress, degraded["progress"]),
                "reward_degradation_pct": loss(base_reward, degraded["reward"]),
                "clean_completion_rate": "" if base_completion is None else base_completion,
                "degraded_completion_rate": "" if degraded["completion"] is None else degraded["completion"],
            })
    robustness_path = results_dir / "robustness_metrics.csv"
    robustness_fields = list(robustness[0]) if robustness else ["algorithm", "condition"]
    with robustness_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=robustness_fields)
        writer.writeheader(); writer.writerows(robustness); handle.flush()

    final_rows = []
    for algorithm in ALGORITHMS:
        row = {"algorithm": algorithm}
        for condition in CONDITIONS:
            metrics = grouped.get((algorithm, condition), [])
            for label, source in (("completion", "destination_completed"), ("collision", "collision"),
                                  ("offroad", "off_road"), ("reward", "reward"),
                                  ("route_progress", "route_progress")):
                avg, sd = mean_sd(metrics, source)
                row[f"{condition}_{label}_mean"] = "" if avg is None else avg
                row[f"{condition}_{label}_std"] = "" if sd is None else sd
        row["episodes_per_condition"] = min((len(grouped.get((algorithm, name), [])) for name in CONDITIONS), default=0)
        row["status"] = "complete" if all(grouped.get((algorithm, name)) for name in CONDITIONS) else "incomplete"
        final_rows.append(row)
    final_path = results_dir / "FINAL_RESULTS.csv"
    final_fields = list(final_rows[0]) if final_rows else ["algorithm", "status"]
    with final_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=final_fields)
        writer.writeheader(); writer.writerows(final_rows); handle.flush()

    figures = results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot_bars(filename: str, title: str, ylabel: str, conditions: tuple[str, ...], source: str):
        fig, ax = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
        x = np.arange(len(ALGORITHMS)); width = 0.8 / max(1, len(conditions))
        any_data = False
        for index, condition in enumerate(conditions):
            means, deviations = [], []
            for algorithm in ALGORITHMS:
                avg, sd = mean_sd(grouped.get((algorithm, condition), []), source)
                means.append(np.nan if avg is None else avg); deviations.append(0.0 if sd is None else sd)
            if not all(np.isnan(value) for value in means):
                any_data = True
                ax.bar(x + (index - (len(conditions) - 1) / 2) * width, means, width,
                       yerr=deviations, capsize=3, label=condition)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xticks(x, [name.upper() for name in ALGORITHMS])
        if any_data: ax.legend(title="Condition")
        else: ax.text(.5, .5, "No completed held-out evaluation data", ha="center", va="center", transform=ax.transAxes)
        ax.grid(axis="y", alpha=.25); fig.savefig(figures / filename, dpi=300); plt.close(fig)

    plot_bars("destination_completion_comparison.png", "Destination completion by algorithm and condition", "Completion rate", tuple(CONDITIONS), "destination_completed")
    plot_bars("collision_rate_comparison.png", "Collision rate by algorithm and condition", "Collision rate", tuple(CONDITIONS), "collision")
    plot_bars("offroad_rate_comparison.png", "Off-road rate by algorithm and condition", "Off-road rate", tuple(CONDITIONS), "off_road")
    plot_bars("route_progress_comparison.png", "Route progress by algorithm and condition", "Peak route progress (%)", tuple(CONDITIONS), "route_progress")
    plot_bars("reward_clean_vs_noise.png", "Reward: clean versus LiDAR noise", "Episode reward", ("clean", "noise"), "reward")
    plot_bars("reward_clean_vs_dropout.png", "Reward: clean versus beam dropout", "Episode reward", ("clean", "dropout"), "reward")
    plot_bars("reward_clean_vs_combined.png", "Reward: clean versus combined degradation", "Episode reward", ("clean", "combined"), "reward")
    plot_bars("completion_clean_vs_degraded.png", "Completion: clean versus degraded conditions", "Completion rate", tuple(CONDITIONS), "destination_completed")

    training_rows = read_csv(results_dir / "episode_metrics.csv")
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    plotted = False
    for algorithm in ALGORITHMS:
        runs = defaultdict(list)
        for row in training_rows:
            if row.get("algorithm") == algorithm:
                runs[row.get("seed", "")].append((int(float(row.get("timestep", 0))), float(row.get("episode_reward", 0))))
        for seed, values in runs.items():
            values.sort()
            if values:
                x = [v[0] for v in values]
                y = np.asarray([v[1] for v in values], dtype=float)
                smooth = np.convolve(y, np.ones(min(10, len(y))) / min(10, len(y)), mode="valid")
                ax.plot(x[len(y)-len(smooth):], smooth, alpha=.18, linewidth=.8)
        merged = [row for rows in runs.values() for row in rows]
        if merged:
            merged.sort()
            values = np.asarray([v[1] for v in merged], dtype=float)
            window = min(10, len(values)); smooth = np.convolve(values, np.ones(window) / window, mode="valid")
            ax.plot([v[0] for v in merged][len(values)-len(smooth):], smooth, linewidth=2, label=algorithm.upper())
            plotted = True
    ax.set_title("Training episode reward versus environment steps (10-episode moving mean)")
    ax.set_xlabel("Timesteps"); ax.set_ylabel("Episode reward"); ax.grid(alpha=.25)
    if plotted: ax.legend()
    else: ax.text(.5, .5, "No completed training episodes yet", ha="center", va="center", transform=ax.transAxes)
    fig.savefig(figures / "training_reward_vs_steps.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    any_robustness = False
    for algorithm in ALGORITHMS:
        rows = [row for row in robustness if row["algorithm"] == algorithm]
        vals = [float(row["completion_degradation_pct"]) if row["completion_degradation_pct"] != "" else np.nan for row in rows]
        if not all(np.isnan(value) for value in vals):
            ax.plot([row["condition"] for row in rows], vals, marker="o", label=algorithm.upper()); any_robustness = True
    ax.axhline(0, color="black", linewidth=.8); ax.set_title("Completion degradation relative to clean baseline")
    ax.set_ylabel("(clean − degraded) / clean × 100 (%)"); ax.set_xlabel("Condition"); ax.grid(alpha=.25)
    if any_robustness: ax.legend()
    else: ax.text(.5, .5, "Robustness unavailable: clean and degraded measurements required", ha="center", va="center", transform=ax.transAxes)
    fig.savefig(figures / "robustness_degradation.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    box_data, labels = [], []
    for algorithm in ALGORITHMS:
        for condition in CONDITIONS:
            vals = [float(row["reward"]) for row in grouped.get((algorithm, condition), [])]
            if vals:
                box_data.append(vals); labels.append(f"{algorithm.upper()}\n{condition}")
    if box_data:
        try:
            ax.boxplot(box_data, tick_labels=labels, showmeans=True)
        except TypeError:
            ax.boxplot(box_data, labels=labels, showmeans=True)
        ax.tick_params(axis="x", labelrotation=35)
    else:
        ax.text(.5, .5, "No completed held-out evaluation data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Seed variability in held-out episode reward"); ax.set_ylabel("Episode reward"); ax.grid(axis="y", alpha=.25)
    fig.savefig(figures / "seed_variability.png", dpi=300); plt.close(fig)

    status_file = results_dir / "matrix_evaluation_status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.is_file() else {}
    complete = status.get("status") == "completed"
    with (results_dir / "FINAL_RESULTS.md").open("w", encoding="utf-8") as handle:
        handle.write("# Urban v3 comparative results\n\n")
        handle.write(f"Run ID: `{run_id}`. Held-out matrix status: **{status.get('status', 'not run')}**.\n\n")
        handle.write("The original benchmark is historical/reference data; these rows come from the separate urban_v3 training and held-out evaluation. Completion and rates are arithmetic episode means; continuous entries show mean ± sample standard deviation across evaluated episodes. Missing/incomplete measurements are left blank and are not treated as zero.\n\n")
        handle.write("Robustness formula: completion and route-progress degradation = `(clean mean − degraded mean) / clean mean × 100`; reward degradation = `(clean mean − degraded mean) / abs(clean mean) × 100`. A zero clean reference is undefined and left blank. Collision/off-road change is reported as percentage-point difference `(degraded rate − clean rate) × 100`.\n\n")
        handle.write("| Algorithm | Clean completion | Clean collision | Clean off-road | Clean reward | Noise completion | Dropout completion | Combined completion | Combined completion degradation | Mean route progress (clean) | Status |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for row in final_rows:
            def fmt(value, sd=None, pct=False):
                if value == "" or value is None: return "—"
                value = float(value)
                if sd not in (None, ""): return f"{value:.3f} ± {float(sd):.3f}"
                return f"{value:.3f}" + ("%" if pct else "")
            rrob = next((item for item in robustness if item["algorithm"] == row["algorithm"] and item["condition"] == "combined"), {})
            handle.write(
                f"| {row['algorithm'].upper()} | {fmt(row.get('clean_completion_mean'), row.get('clean_completion_std'))} | "
                f"{fmt(row.get('clean_collision_mean'), row.get('clean_collision_std'))} | "
                f"{fmt(row.get('clean_offroad_mean'), row.get('clean_offroad_std'))} | "
                f"{fmt(row.get('clean_reward_mean'), row.get('clean_reward_std'))} | "
                f"{fmt(row.get('noise_completion_mean'), row.get('noise_completion_std'))} | "
                f"{fmt(row.get('dropout_completion_mean'), row.get('dropout_completion_std'))} | "
                f"{fmt(row.get('combined_completion_mean'), row.get('combined_completion_std'))} | "
                f"{fmt(rrob.get('completion_degradation_pct'), pct=True)} | "
                f"{fmt(row.get('clean_route_progress_mean'), row.get('clean_route_progress_std'))} | {row['status']} |\n"
            )
        if not complete:
            handle.write("\n## Incomplete data\n\n")
            handle.write(f"Completed held-out episodes: {status.get('completed_episodes', 0)} of {status.get('expected_episodes_for_available_models', 0)} expected for available checkpoints. Missing model seeds: {status.get('missing_models', [])}. No missing episode was imputed.\n")
        handle.write("\n## Interpretation\n\n")
        if complete:
            handle.write("Use the accompanying CSV and figures to discuss task completion, safety events, route progress, reward, and degradation separately. Do not rank algorithms universally on one metric alone.\n")
        else:
            handle.write("These files are a live/incomplete report. Do not draw final algorithm rankings until every planned run and held-out condition is complete.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the fixed urban_v3 held-out matrix and produce comparison tables and plots.")
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    args = parser.parse_args()
    model_root = args.model_root if args.model_root.is_absolute() else ROOT / args.model_root
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Run results directory does not exist: {results_dir}")
    if not args.skip_evaluation:
        status = run_evaluation_matrix(model_root, results_dir, args.run_id)
        print(f"Held-out evaluation status: {status['status']} ({status['completed_episodes']}/{status['expected_episodes_for_available_models']} episodes)", flush=True)
    if not args.skip_analysis:
        write_summary_and_plots(results_dir, args.run_id)
        print(f"Wrote final tables and figures under {results_dir}", flush=True)


if __name__ == "__main__":
    main()
