from __future__ import annotations

import argparse

import pytest

from scripts.evaluate_urban_models import (
    ALGORITHMS,
    _new_run_directory,
    make_scenarios,
    write_summary,
)
from autonomous_rl.config import ROAD_CONDITIONS


def test_evaluation_matrix_is_fixed_and_cross_map_for_all_algorithms():
    scenarios = make_scenarios()
    assert len(scenarios) == 7
    assert {scenario["road_condition"] for scenario in scenarios} <= set(ROAD_CONDITIONS)
    assert {scenario["name"] for scenario in scenarios} == {
        "empty_road", "light_traffic", "moderate_traffic", "static_obstacles",
        "multi_turn_route", "destination_stop", "held_out_degradation",
    }
    assert {scenario["map_id"] for scenario in scenarios} == {
        "small_city_block", "complex_intersections", "residential",
    }
    # One shared scenario object matrix is passed to each algorithm by evaluate().
    assert ALGORITHMS == ("dqn", "ppo", "sac", "ddpg")


def test_evaluation_creates_unique_output_and_never_reuses_a_run_id(tmp_path):
    output = _new_run_directory(tmp_path, "case_a")
    assert output.is_dir()
    with pytest.raises(FileExistsError):
        _new_run_directory(tmp_path, "case_a")


def test_evaluation_rejects_raw_results_output(tmp_path):
    from scripts.evaluate_urban_models import ROOT

    raw_root = ROOT / "results" / "raw"
    if raw_root.is_dir():
        with pytest.raises(ValueError, match="results/raw"):
            _new_run_directory(raw_root, "forbidden")
    with pytest.raises(ValueError, match="results/raw"):
        _new_run_directory(ROOT / "results", "raw")


def test_summary_does_not_overwrite_existing_output(tmp_path):
    target = tmp_path / "summary.md"
    target.write_text("keep", encoding="utf-8")
    args = argparse.Namespace(seeds=[101], episodes=1, algorithms=["dqn"])
    with pytest.raises(FileExistsError):
        write_summary([], target, args, make_scenarios()[:1], [101], legacy=False)
    assert target.read_text(encoding="utf-8") == "keep"
