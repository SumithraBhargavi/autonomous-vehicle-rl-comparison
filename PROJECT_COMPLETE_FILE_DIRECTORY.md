# Project Complete File & Folder Catalog

**Project Title:** Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control  
**Team:** Team 14  
**Environment Platform:** Custom Kinematic Urban Driving Platform (`urban_v3`)  
**Algorithms:** Deep Q-Network (DQN), Proximal Policy Optimization (PPO), Soft Actor-Critic (SAC), Deep Deterministic Policy Gradient (DDPG)  

---

## 1. High-Level Workspace Architecture

```
RL Project/
│
├── autonomous_rl/              <-- Core Python package (Physics, Sensors, Agents, Supervisor)
│   ├── agents/                 <-- Model factory and Stable-Baselines3 registry
│   └── environment/            <-- Gymnasium environment, kinematic vehicle, LiDAR, maps, traffic
│
├── configs/                    <-- YAML configuration specifications
├── models/                     <-- 12 frozen trained neural network checkpoints (read-only)
├── results/                    <-- Validated benchmark datasets, CRN fault results, figures
├── scripts/                    <-- Production training, benchmark evaluation, and live GUI demo
├── tests/                      <-- Complete pytest verification suite (139 tests)
├── overleaf_project/           <-- Full LaTeX thesis project, chapters, tables, and figures
│
├── .gitignore                  <-- Git exclusion rules (virtual environments, cache, checkpoints)
├── complete_file_list.txt      <-- Exhaustive file registry
├── requirements.txt            <-- Package dependencies
├── pytest.ini                  <-- Testing configuration
│
├── RL_Final_Project_Report_Team_14.pdf          <-- Compiled 69-page thesis PDF report
├── RL_Final_Project_Report_Team_14_Overleaf.zip  <-- Uploadable Overleaf project archive
│
├── END_SEM_PROJECT_REVIEW_GUIDE.md              <-- Master review & defense handbook
├── END_TO_END_PIPELINE_EXPLANATION.md           <-- Detailed end-to-end data pipeline guide
├── FACULTY_VIVA_LIVE_TRAINING_GUIDE.md          <-- Live training execution guide for examiners
├── CONTROLLED_FAULT_COMPARISON_REPORT.md        <-- Comprehensive CRN fault experiment report
└── URBAN_EXPERIMENT_CONTRACT_V3.md              <-- Formal observation & action contract spec
```

---

## 2. `autonomous_rl/` — Core Simulation & RL Engine

This package houses the vehicle dynamics, 32-beam LiDAR sensor, reward shaping, multi-lane road networks, and the runtime safety shield.

### Root Package Files
| File Path | Description & Functional Role |
| :--- | :--- |
| `autonomous_rl/__init__.py` | Initializes the `autonomous_rl` Python package namespace. |
| `autonomous_rl/config.py` | **Central Configuration Dataclasses:**<br>• `VehicleConfig`: Wheelbase ($2.8\text{m}$), maximum velocity ($24.0\text{ m/s}$), drag coefficient, mass.<br>• `LidarConfig`: 32 beams, $270^\circ$ FOV, $30.0\text{m}$ range, noise & dropout rates.<br>• `TrainingConfig`: Timesteps, random seeds, evaluation frequencies.<br>• `SupervisorConfig`: Safety thresholds ($\text{TTC} \le 1.8\text{s}$, curb margin $0.4\text{m}$). |
| `autonomous_rl/supervisor.py` | **Runtime Safety Supervisor Shield:**<br>• Intercepts RL actions at runtime: $S : (a^{\text{RL}}_t, s_t) \to a^{\text{safe}}_t$.<br>• **TTC Monitor:** Calculates forward range and relative speed ($\text{TTC} = d_{\text{front}} / v_{\text{rel}}$); triggers emergency deceleration if $\text{TTC} \le 1.8\text{s}$.<br>• **Road Boundary Monitor:** Proportional steering correction if vehicle comes within $0.4\text{m}$ of curbs.<br>• **Traffic Signal Monitor:** Enforces red light stopline compliance.<br>• Tracks policy autonomy: `rl_accepted_steps`, `intervention_rate`, `safety_override_count`. |
| `autonomous_rl/inference.py` | **Robust Model Loader for Testing & Inference:**<br>• `load_for_inference()` validates checkpoint contract compatibility (`urban_v3`).<br>• Checks observation space ($50$) and action space shapes.<br>• **Resilience Fallback (Lines 59–68):** If Stable-Baselines3 detects an optimizer parameter-group mismatch across PyTorch versions, it safely extracts policy weights only, sets `model.policy.set_training_mode(False)`, and runs deterministic inference cleanly without crashing. |
| `autonomous_rl/metrics.py` | Helper routines computing Cross-Track Error (CTE), heading alignment, and route progression percentages. |
| `autonomous_rl/evaluation.py` | Evaluation rollouts aggregator computing mean returns, episode lengths, and collision rates across test seeds. |
| `autonomous_rl/training.py` | Early toy training prototype for simple racetrack loops (superseded by `scripts/train_urban_models.py`). |

---

### Submodule: `autonomous_rl/agents/` (Model Registry)
| File Path | Description & Functional Role |
| :--- | :--- |
| `autonomous_rl/agents/__init__.py` | Exposes model factory constructors. |
| `autonomous_rl/agents/registry.py` | **Stable-Baselines3 Model Factory:**<br>• Maps algorithm names (`"dqn"`, `"ppo"`, `"sac"`, `"ddpg"`) to SB3 model classes.<br>• Configures Multi-Layer Perceptron (MLP) policies with 2 hidden layers of $[256, 256]$ units.<br>• Configures learning rates, replay buffer capacities ($100,000$), batch sizes ($256$), and discount factor $\gamma = 0.99$. |

---

### Submodule: `autonomous_rl/environment/` (Simulation Physics & Sensors)
| File Path | Description & Functional Role |
| :--- | :--- |
| `autonomous_rl/environment/__init__.py` | Exposes Gymnasium environment classes. |
| `autonomous_rl/environment/urban_environment.py` | **Master Gymnasium Environment (`urban_v3`):**<br>• Main class `UrbanDrivingEnv(gym.Env)`.<br>• Manages episode lifecycle: `reset()`, `step()`, collision checks, and terminations.<br>• Assembles the **50-dimensional observation vector**: 32 LiDAR beams + 18 state/navigation features.<br>• Decodes discrete actions for DQN (42 bins) and continuous commands for PPO/SAC/DDPG. |
| `autonomous_rl/environment/vehicle.py` | **Kinematic Bicycle Dynamics:**<br>• Computes vehicle physics equations: $\dot{x} = v \cos(\psi + \beta)$, $\dot{y} = v \sin(\psi + \beta)$, $\dot{\psi} = \frac{v}{L_w}\cos(\beta)\tan(\delta)$, $\dot{v} = a - c_{\text{drag}}v^2$. |
| `autonomous_rl/environment/lidar.py` | **32-Beam Synthetic Raycast LiDAR:**<br>• Casts 32 rays over a $270^\circ$ FOV against curbs, dynamic traffic cars, crossing pedestrians, and obstacles.<br>• Normalizes distance outputs to $[0.0, 1.0]$. |
| `autonomous_rl/environment/sensor_degradation.py` | **Sensor Fault Injector:**<br>• Injects zero-mean Gaussian range noise ($\sigma \in \{0.15, 0.25, 0.50\}$).<br>• Injects independent Bernoulli beam dropout ($p \in \{0.10, 0.25, 0.50\}$). |
| `autonomous_rl/environment/reward.py` | **Calibrated Reward Formulation:**<br>• Resolves the "reward cliff" by setting stall penalty $R_{\text{stall}} = -60.0$, collision penalty $R_{\text{collision}} = -100.0$, and forward cruising incentive $R_{\text{cruise}} = 0.25 \times v$. |
| `autonomous_rl/environment/urban_map.py` | **Road Topologies:**<br>• Implements multi-lane road graphs: `small_city_block`, `complex_intersections`, and `residential`. |
| `autonomous_rl/environment/urban_entities.py` | **Dynamic Traffic Actors:**<br>• Intelligent Driver Model (IDM) background vehicles, crossing pedestrians, static obstacles, and signalized intersections. |
| `autonomous_rl/environment/route_planner.py` | Computes global shortest path route planning, active waypoints, and distance to destination. |
| `autonomous_rl/environment/track.py` | Helper interpolation module for continuous waypoint trajectories and centerline tracking. |
| `autonomous_rl/environment/urban_renderer.py` | Top-down 2D graphics rendering engine used by the interactive visual demo GUI. |
| `autonomous_rl/environment/driving_env.py` | Legacy base environment preserved for backwards compatibility. |
| `autonomous_rl/environment/traffic.py` | Legacy traffic spawner for simple circular tracks. |

---

## 3. `configs/` — Simulation Specifications

* [configs/default.yaml](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/configs/default.yaml) — Default hyperparameters for agents, physical parameters, and environment settings.
* [configs/experiment_matrix.yaml](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/configs/experiment_matrix.yaml) — Benchmark matrix definitions specifying algorithms, seeds, and map sets.

---

## 4. `scripts/` — Execution Scripts

### Core Production Scripts
| Script Name | Purpose & Functionality |
| :--- | :--- |
| `scripts/urban_visual_demo.py` | **Interactive Presentation GUI:**<br>• Renders live 2D top-down simulation with Tkinter.<br>• Displays real-time HUD telemetry: speedometer, steering indicator, CTE, collision warning.<br>• **Live Keys:** `S` toggles Safety Supervisor ON/OFF live; `N`/`D` injects live LiDAR noise/dropout. |
| `scripts/run_controlled_fault_comparison.py` | **CRN Experiment Runner:**<br>• Executes 3,360 matched episodes using Common Random Numbers (CRN) across 7 sensor conditions.<br>• Computes relative degradation ($D_M$), bootstrap confidence intervals, and Wilcoxon signed-rank tests. |
| `scripts/validate_controlled_comparison.py` | **Automated Statistical Fairness Auditor:**<br>• Verifies that all 4 algorithms were evaluated on bitwise-identical scenarios without confounding bias (`PASS`). |
| `scripts/train_urban_models.py` | **Master Training Orchestrator:**<br>• Trained the 12 frozen models over 200,704 steps without a supervisor.<br>• Also supports fast live demo training in 20–30 seconds (`--timesteps 5000`). |
| `scripts/urban_v3_results.py` | **Held-Out Benchmark Evaluator:**<br>• Evaluates the 12 frozen checkpoints over 1,200 episodes in both RAW and Supervised modes. |
| `scripts/render_report_pdf.py` | Compiles LaTeX chapters, tables, and figures into `RL_Final_Project_Report_Team_14.pdf`. |
| `scripts/pack_overleaf_zip.py` | Packages `overleaf_project/` into an uploadable Overleaf `.zip` archive. |
| `scripts/generate_architecture_diagram.py` | Generates the high-resolution System Architecture diagram (Figure 3.1). |

### Secondary / Diagnostic Utilities
| Script Name | Purpose & Functionality |
| :--- | :--- |
| `scripts/evaluate_urban_models.py` | Intermediate model evaluation runner (superseded by `urban_v3_results.py`). |
| `scripts/run_final_experimental_study.py` | Precursor multi-scenario study (superseded by `run_controlled_fault_comparison.py`). |
| `scripts/run_urban_demo.py` | Headless CLI demo runner. |
| `scripts/compare_reward_fix.py` | One-time diagnostic script comparing policies before and after fixing the reward cliff. |
| `scripts/device_benchmark.py` | Measures simulation steps-per-second on CPU vs. GPU. |
| `scripts/pilot_validation.py` | Initial pilot test validator. |
| `scripts/summarize_training_curves.py` | Generates training curve summaries. |
| `scripts/validate_12_models.py` | Verifies checkpoint checksums. |
| `scripts/verify_checkpoints.py` & `verify_faults.py` | Diagnostic sanity checks. |
| `scripts/generate_results.py` | Helper script that aggregated early benchmark tables. |

---

## 5. `models/` — Trained Neural Network Checkpoints

Located in `models/urban_v3/runs/urban_v3_final_reward_fixed/`:
Contains the **12 frozen models** evaluated in all final publications:
* `dqn/` $\to$ `seed_101/`, `seed_202/`, `seed_303/`
* `ppo/` $\to$ `seed_101/`, `seed_202/`, `seed_303/`
* `sac/` $\to$ `seed_101/`, `seed_202/`, `seed_303/`
* `ddpg/` $\to$ `seed_101/`, `seed_202/`, `seed_303/`

### Files Inside Each Checkpoint Folder:
* `model_final.zip` — The final neural network policy weights after 200,704 steps (used in benchmarks & GUI demo).
* `model_best.zip` — The checkpoint that achieved the highest reward during training evaluations.
* `training_config.json` — Exact training parameters, random seeds, and the 50-feature observation map.
* `selection_eval/best_model.zip` & `evaluation.csv` — Validation rollouts during training.

---

## 6. `results/` — Validated Benchmark Datasets

### A. Controlled Fault Experiment (`results/urban_v3/controlled_fault_comparison/`)
* `scenario_manifest.csv` — 20 matched scenarios specifying bitwise-identical initial states and traffic.
* `controlled_paired_episode_results.csv` — Raw log of all 3,360 simulation episodes.
* `controlled_paired_summary.csv` — Aggregated means and standard deviations across conditions.
* `fault_degradation_by_algorithm.csv` — Relative degradation calculations ($D_M$).
* `pairwise_algorithm_comparison.csv` — Head-to-head 95% bootstrap confidence intervals.
* `statistical_comparison.csv` — Wilcoxon signed-rank non-parametric test statistics.
* `tables/` — LaTeX tables (`raw_table_a_noise_severity.tex`, `supervisor_table_b_dropout_severity.tex`).
* `figures/` — 12 publication-quality plots (RAW and Supervised degradation curves).

### B. Held-Out Benchmark (`results/urban_v3/final_raw_vs_supervisor/`)
* `raw/raw_episode_results.csv` — 1,200 episodes of unassisted RL driving.
* `supervisor/supervisor_episode_results.csv` — 1,200 episodes under the Safety Supervisor.
* `tables/RAW_VS_SUPERVISOR.md` — Direct comparison table (Raw vs. Supervised completion and collision).
* `figures/` — 38 comparison bar charts and progression graphs.

### C. Master Training Logs (`results/urban_v3/urban_v3_final_reward_fixed/`)
* `training_metrics.csv` — 3.0 MB of per-step loss and return records streamed during training.
* `episode_metrics.csv` — Per-episode metrics across all 12 models.
* `FINAL_RESULTS.csv` & `FINAL_RESULTS.md` — Official benchmark summary table.
* `figures/training_reward_vs_steps.png` — Learning curves showing reward progression over steps.

---

## 7. `tests/` — Pytest Verification Suite (139 Tests Passing)

* [tests/test_environment.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_environment.py) — Verifies action spaces, step return signatures, and reset logic.
* [tests/test_urban_supervisor.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_urban_supervisor.py) — Tests TTC emergency braking and boundary steering corrections.
* [tests/test_urban_v3_contract.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_urban_v3_contract.py) — Validates the 50-dimensional observation space and 32-beam LiDAR sensor.
* [tests/test_urban_map_switching.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_urban_map_switching.py) — Verifies seamless switching between road topologies.
* [tests/test_regression_fixes.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_regression_fixes.py) — Regression tests ensuring the reward-cliff stall bug does not return.
* [tests/test_urban_training_safety.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_urban_training_safety.py) & [test_urban_evaluation_safety.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_urban_evaluation_safety.py) — Guard rails preventing accidental overwriting of frozen models.
* [tests/test_urban_demo.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_urban_demo.py), [test_run_urban_demo.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_run_urban_demo.py), [test_urban_presentation_demo.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_urban_presentation_demo.py) — Tests headless visualization and GUI state updates.
* [tests/test_research_components.py](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/tests/test_research_components.py) — Validates sensor noise distributions and statistical math.

---

## 8. `overleaf_project/` — Formal Thesis & LaTeX Source

* [overleaf_project/main.tex](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/overleaf_project/main.tex) — LaTeX document master file.
* [overleaf_project/references.bib](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/overleaf_project/references.bib) — 16 peer-reviewed academic citations.
* `pages/`: University front matter:
  * `title_page.tex` (Title, student names, register numbers).
  * `certificate.tex` (Bonafide certificate).
  * `declaration.tex` (Candidate declaration).
  * `acknowledgement.tex` (Acknowledgements).
  * `abstract.tex` (Project abstract).
* `chapters/`: The 8 formal thesis chapters:
  * `01_introduction.tex`, `02_literature_review.tex`, `03_methodology.tex`, `04_experimental_setup.tex`, `05_results.tex`, `06_discussion.tex`, `07_limitations_future_work.tex`, `08_conclusion.tex`.
* `tables/`: Editable LaTeX tables (Table 1: Configuration, Table 2: RAW, Table 3: Supervisor, Table 4: Fault Tolerance, Table 5: Selection Rationale).
* `figures/`: Vector plots and environment screenshots embedded in the report.

---

## 9. Root Project Documents & Deliverables

* [END_SEM_PROJECT_REVIEW_GUIDE.md](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/END_SEM_PROJECT_REVIEW_GUIDE.md) — Master viva voce defense handbook, executive summary, and examiners' Q&A guide.
* [END_TO_END_PIPELINE_EXPLANATION.md](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/END_TO_END_PIPELINE_EXPLANATION.md) — Step-by-step walkthrough of the pipeline from simulation to evaluation.
* [FACULTY_VIVA_LIVE_TRAINING_GUIDE.md](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/FACULTY_VIVA_LIVE_TRAINING_GUIDE.md) — Guide and copy-paste commands for handling live training requests during project review.
* [CONTROLLED_FAULT_COMPARISON_REPORT.md](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/CONTROLLED_FAULT_COMPARISON_REPORT.md) — Comprehensive scientific report on the 3,360-episode CRN experiment.
* [URBAN_EXPERIMENT_CONTRACT_V3.md](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/URBAN_EXPERIMENT_CONTRACT_V3.md) — Formal specification of observation and action spaces.
* [RL_Final_Project_Report_Team_14.pdf](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/RL_Final_Project_Report_Team_14.pdf) — Compiled 69-page thesis PDF report.
* [RL_Final_Project_Report_Team_14_Overleaf.zip](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/RL_Final_Project_Report_Team_14_Overleaf.zip) — Ready-to-upload Overleaf project zip archive.
* [requirements.txt](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/requirements.txt) — Python dependencies list.
* [pytest.ini](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/pytest.ini) — Configuration for running unit tests.
* [.gitignore](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/.gitignore) — Git ignore configuration file.
