# End-to-End System Pipeline & Training Architecture Guide

**Project Title:** Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control  
**Team:** Team 14  
**Primary Environment:** Custom Kinematic Urban Driving Platform (`urban_v3`)  
**Algorithms Evaluated:** Deep Q-Network (DQN), Proximal Policy Optimization (PPO), Soft Actor-Critic (SAC), Deep Deterministic Policy Gradient (DDPG)  
**Execution Runtime:** Python 3.12 (`.venv-urban312`) with PyTorch CUDA (`2.14.1+cu130`) & Stable-Baselines3  

---

## 1. Executive Pipeline Architecture

```mermaid
flowchart TD
    subgraph EnvLayer["1. Simulation & Kinematics Engine (autonomous_rl/)"]
        Env["UrbanDrivingEnv (urban_environment.py)"]
        Veh["Kinematic Bicycle Model (vehicle.py)"]
        Lidar["32-Beam 270° Raycast LiDAR (lidar.py)"]
        Maps["Road Networks: residential, small_city, complex (urban_map.py)"]
        Traffic["Dynamic Traffic, Pedestrians & Signals (urban_entities.py)"]
        Reward["Calibrated Reward Function: R_stall = -60.0 (reward.py)"]
    end

    subgraph TrainLayer["2. Independent Training Phase (200,704 Steps)"]
        TrainScript["scripts/train_urban_models.py"]
        Registry["Model Builder (autonomous_rl/agents/registry.py)"]
        Weights["12 Frozen Checkpoints: models/urban_v3/runs/urban_v3_final_reward_fixed/"]
        TrainLogs["Training Logs: results/urban_v3/urban_v3_final_reward_fixed/"]
    end

    subgraph EvalBench["3. Held-Out Benchmark (1,200 Episodes)"]
        EvalScript["scripts/urban_v3_results.py"]
        RawBranch["RAW Mode (Independent RL Policy)"]
        SupBranch["Supervised Mode (autonomous_rl/supervisor.py Shield)"]
        BenchOut["results/urban_v3/final_raw_vs_supervisor/"]
    end

    subgraph FaultBench["4. Controlled Paired Fault Study (3,360 Episodes)"]
        CRN["Common Random Numbers (CRN)"]
        Perturb["Sensor Degradation (sensor_degradation.py)"]
        CRNRunner["scripts/run_controlled_fault_comparison.py"]
        CRNOut["results/urban_v3/controlled_fault_comparison/"]
        Audit["scripts/validate_controlled_comparison.py"]
    end

    subgraph PresLayer["5. Presentation & Deliverables"]
        DemoGUI["Interactive Telemetry GUI: scripts/urban_visual_demo.py"]
        Overleaf["LaTeX Thesis: overleaf_project/ --> RL_Final_Project_Report_Team_14.pdf"]
    end

    EnvLayer --> TrainLayer
    TrainLayer --> EvalBench
    TrainLayer --> FaultBench
    EvalBench --> PresLayer
    FaultBench --> PresLayer
```

---

## 2. Phase-by-Phase End-to-End Breakdown

### Phase 1: Simulation & Physics Engine (`autonomous_rl/`)
Before any training or evaluation occurs, the simulation environment compiles the physical, sensory, and reward rules:

1. **Vehicle Kinematics (`autonomous_rl/environment/vehicle.py`):**
   * Computes continuous kinematic bicycle model equations:
     $$\dot{x} = v \cos(\psi + \beta), \quad \dot{y} = v \sin(\psi + \beta), \quad \dot{\psi} = \frac{v}{L_w}\cos(\beta)\tan(\delta)$$
   * Wheelbase $L_w = 2.8\text{ m}$, simulation time-step $dt = 0.1\text{ s}$, maximum speed $v_{\max} = 24.0\text{ m/s}$.
2. **LiDAR Raycasting (`autonomous_rl/environment/lidar.py`):**
   * Configured via `LidarConfig` (`autonomous_rl/config.py`).
   * Emits **32 rays** over a $270^\circ$ Field of View with a $30.0\text{ m}$ maximum detection range.
3. **Calibrated Reward Function (`autonomous_rl/environment/reward.py`):**
   * Solves the historic "reward cliff" where agents stalled at zero speed:
     $$R_t = R_{\text{progress}} + R_{\text{cruise}} + R_{\text{lane}} - R_{\text{collision}} - R_{\text{offroad}} - R_{\text{stall}}$$
   * Penalties: $R_{\text{stall}} = -60.0$, $R_{\text{collision}} = -100.0$, $R_{\text{offroad}} = -50.0$.
   * Incentives: $R_{\text{cruise}} = 0.25 \times v$ (encourages maintaining traffic speeds).
4. **Master Gymnasium Environment (`autonomous_rl/environment/urban_environment.py`):**
   * Packages perception and state into a versioned **50-dimensional observation vector**:
     * $32$ LiDAR distance values (`lidar_00` to `lidar_31`).
     * $18$ state/navigation features (`speed`, `steering`, `signed_route_cte`, `heading_error`, `route_progress`, `destination_distance/bearing`, traffic lights, pedestrian proximity).

---

### Phase 2: Independent Model Training

* **Orchestrating Script:** `scripts/train_urban_models.py`
* **Command:**
  ```powershell
  .\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py --timesteps 200704 --maps small_city_block complex_intersections residential --device cuda
  ```
* **How It Runs:**
  1. Imports `build_model` from `autonomous_rl/agents/registry.py` to instantiate Stable-Baselines3 agents (`DQN`, `PPO`, `SAC`, `DDPG`) using Multi-Layer Perceptron (MLP) policies with $[256, 256]$ hidden layers.
  2. Trains all 4 algorithms across 3 random seeds (`101`, `202`, `303`), yielding **12 independent training runs**.
  3. Trains each model for **200,704 environment steps**.
  4. **Crucial Rule:** The Safety Supervisor is **NOT ACTIVE during training**. Each agent learns purely through trial and error directly from unconstrained environment interactions.
* **Where Weights and Configurations are Saved:**
  Inside `models/urban_v3/runs/urban_v3_final_reward_fixed/{algo}/seed_{seed}/`:
  * `model_final.zip` — Final neural network weights after 200,704 steps.
  * `model_best.zip` — Best evaluated checkpoint weights.
  * `training_config.json` — Observation specification (50 features), action contracts, seeds, and hyperparameters.
  * `selection_eval/best_model.zip` & `evaluation.csv` — Validation rollouts.
* **Where Training Progression Logs are Saved:**
  Inside `results/urban_v3/urban_v3_final_reward_fixed/`:
  * `training_metrics.csv` (3.0 MB) — Per-step metrics streamed live with immediate disk flush.
  * `episode_metrics.csv` (2.6 MB) — Full episode records (returns, lengths, progress, collisions).
  * `figures/training_reward_vs_steps.png` — Visual training learning curves.

---

### Phase 3: Official 1,200-Episode Held-Out Benchmark

* **Orchestrating Script:** `scripts/urban_v3_results.py`
* **What It Loads:** Loads the 12 frozen `model_final.zip` files from `models/urban_v3/runs/urban_v3_final_reward_fixed/`.
* **The Dual Execution Paradigms:**
  Evaluates 20 fixed held-out seeds $\times$ 3 model seeds $\times$ 4 algorithms = 240 episodes per condition (1,200 total uniquely executed episodes):
  1. **RAW Mode (Independent Driving):**
     * Actions are applied directly to the vehicle actuators: $a_t = \pi_\theta(s_t)$.
     * Raw Episode Data: `results/urban_v3/final_raw_vs_supervisor/raw/raw_episode_results.csv`
     * Algorithmic Summary: `results/urban_v3/final_raw_vs_supervisor/raw/raw_summary_by_algorithm.csv`
  2. **Supervised Mode (RL + Safety Supervisor):**
     * Model proposes action $a_t$; `autonomous_rl/supervisor.py` intercepts it:
       * **Time-to-Collision (TTC) Monitor:** If $\text{TTC} \le 1.8\text{ s}$, enforces emergency deceleration ($a_{\text{cmd}} = -1.0$).
       * **Road Boundary Monitor:** If distance to curb $< 0.4\text{ m}$, injects corrective steering ($\delta_{\text{safe}} = -k_p d_{\text{err}}$).
       * **Signal Monitor:** Enforces red-light stopline compliance.
     * Supervised Episode Data: `results/urban_v3/final_raw_vs_supervisor/supervisor/supervisor_episode_results.csv`
     * Algorithmic Summary: `results/urban_v3/final_raw_vs_supervisor/supervisor/supervisor_summary_by_algorithm.csv`
* **Comparison & Output Files:**
  * Summary Markdown Table: `results/urban_v3/final_raw_vs_supervisor/tables/RAW_VS_SUPERVISOR.md`
  * 38 Publication Figures: `results/urban_v3/final_raw_vs_supervisor/figures/` (including `COMPARE_01_completion_raw_vs_supervisor.png`, `COMPARE_08_intervention_rate_by_algorithm.png`, etc.).

---

### Phase 4: Controlled Sensor Fault-Tolerance Study (3,360 Episodes with CRN)

To eliminate environmental confounding (e.g., an agent failing because a pedestrian randomly appeared rather than due to sensor noise), a strictly controlled experiment was conducted:

* **Orchestrating Script:** `scripts/run_controlled_fault_comparison.py`
* **Methodology — Common Random Numbers (CRN):**
  * Schedules bitwise-identical dynamic traffic trajectories, initial vehicle poses, and LiDAR perturbation seeds across all 4 algorithms.
* **Fault Injector (`autonomous_rl/environment/sensor_degradation.py`):**
  * **Gaussian Range Noise:** $\sigma \in \{0.15, 0.25, 0.50\}$
  * **LiDAR Beam Dropout:** $p \in \{0.10, 0.25, 0.50\}$
  * **Clean Baseline:** $\sigma = 0.0, p = 0.0$
  * Evaluated across 7 conditions $\times$ 4 algorithms $\times$ 3 seeds $\times$ 20 scenarios $\times$ 2 execution modes (RAW vs. Supervised) = **3,360 matched episodes**.
* **Metrics & Statistical Calculations:**
  * `scenario_manifest.csv` — Exact specifications of the 20 matched scenarios.
  * `controlled_paired_episode_results.csv` — Raw log of all 3,360 episodes.
  * `fault_degradation_by_algorithm.csv` — Relative degradation calculation:
    $$D_M = \frac{M_{\text{clean}} - M_{\text{fault}}}{|M_{\text{clean}}|} \times 100\%$$
  * `statistical_comparison.csv` — Two-sided **Wilcoxon signed-rank non-parametric tests** and **1,000 bootstrap 95% confidence intervals**.
  * `tables/raw_table_a_noise_severity.tex`, etc. — Direct LaTeX tables for thesis inclusion.
  * `figures/` — 12 publication-quality plots.

---

### Phase 5: Automated Statistical Fairness Audit

* **Orchestrating Script:** `scripts/validate_controlled_comparison.py`
* **What It Does:**
  1. Inspects `controlled_paired_episode_results.csv` and `scenario_manifest.csv`.
  2. Verifies that every algorithm experienced bitwise-identical initial positions, traffic states, and fault realizations.
  3. Validates checkpoint hashes and statistical distributions.
  4. Returns `PASS`, guaranteeing zero experimental contamination.

---

### Phase 6: Interactive Presentation & Telemetry GUI

* **Orchestrating Script:** `scripts/urban_visual_demo.py`
* **Command:**
  ```powershell
  .\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py --presentation --map residential
  ```
* **Execution & Features:**
  1. Loads `model_final.zip` for any selected algorithm (`DQN`, `PPO`, `SAC`, `DDPG`).
  2. Draws top-down 2D simulation using `autonomous_rl/environment/urban_renderer.py`.
  3. Displays a real-time Heads-Up Telemetry Display (HUD):
     * Speedometer & Throttle/Brake gauge.
     * Steering angle indicator.
     * Cross-Track Error (CTE) & heading deviation.
     * Supervisor intervention badge.
  4. **Live Presentation Keybindings:**
     * **`S` key:** Toggles the Runtime Safety Supervisor ON/OFF live, allowing examiners to directly observe how an unshielded policy drifts off-course while the supervisor instantly restores corridor compliance.
     * **`N` / `D` keys:** Injects live Gaussian noise or beam dropout so examiners can watch the LiDAR beams fluctuate and observe vehicle stability in real time.
     * **`M` key:** Cycles between maps (`small_city_block`, `complex_intersections`, `residential`).

---

### Phase 7: Thesis & Report Deliverables

* **Source Directory:** `overleaf_project/`
* **Compiled PDF:** `RL_Final_Project_Report_Team_14.pdf`
* **Structure:**
  * Front matter: University crests, title page, bonafide certificate, declaration, acknowledgements, abstract.
  * Chapters 1–8: Introduction, Literature Review, Methodology, Experimental Setup, Results & Comparative Analysis, Discussion, Limitations & Future Work, Conclusion.
  * Embedded Tables & Figures: Loaded directly from `tables/table_*.tex` and `figures/*.png`.

---

## 3. Data & File Traceability Matrix

| Stage | Script / File | Inputs Loaded | Outputs / Weights Generated |
| :--- | :--- | :--- | :--- |
| **Physics & Env** | `autonomous_rl/environment/urban_environment.py` | `vehicle.py`, `lidar.py`, `reward.py`, `urban_map.py` | 50-dimensional observation space, Gymnasium step/reset API |
| **Training** | `scripts/train_urban_models.py` | `urban_environment.py`, `registry.py` | `models/urban_v3/runs/.../model_final.zip`, `training_metrics.csv` |
| **Benchmark** | `scripts/urban_v3_results.py` | `model_final.zip` (12 models) | `raw_episode_results.csv`, `supervisor_episode_results.csv`, 38 figures |
| **CRN Faults** | `scripts/run_controlled_fault_comparison.py` | `model_final.zip`, `sensor_degradation.py` | `controlled_paired_episode_results.csv`, `statistical_comparison.csv` |
| **Audit** | `scripts/validate_controlled_comparison.py` | `controlled_paired_episode_results.csv` | Fairness verification report (`PASS`) |
| **Live Demo** | `scripts/urban_visual_demo.py` | `model_final.zip`, `urban_renderer.py`, `supervisor.py` | Real-time Tkinter GUI with HUD & live fault toggles |
| **Thesis PDF** | `overleaf_project/main.tex` | `chapters/*.tex`, `tables/*.tex`, `figures/*.png` | `RL_Final_Project_Report_Team_14.pdf` |

---

## 4. Key Defense Points for Examiners (Viva Voce)

1. **Did you train the models with the supervisor?**
   * **No.** All 12 models were trained 100% independently (pure RL) without any supervisor. The supervisor is an active **runtime verification shield** applied strictly during deployment. Model weights remain completely frozen during evaluation.
2. **Is your LiDAR sensor 16-beam or 32-beam?**
   * It is **32-beam LiDAR** with a $270^\circ$ FOV and $30.0\text{ m}$ range. Combined with 18 vehicle and traffic features, the input tensor to the neural networks is **50-dimensional**.
3. **Why was DQN selected as the primary demonstrator?**
   * DQN is selected based on a balanced **multi-objective criterion**: it achieved the highest raw route progress ($48.2\%$), highest operating speed ($7.71\text{ m/s}$), highest policy autonomy ($39.6\%$ action acceptance vs. only $9.5\%$ for PPO), and demonstrated superior resilience under Gaussian noise and beam dropout.
4. **Why did PPO achieve 30% completion under supervision?**
   * PPO maintains strong forward velocity intent, but its lateral steering policy is unstable ($46.7\%$ raw off-road rate). When combined with the Safety Supervisor, the supervisor corrects steering ($90.5\%$ intervention rate), allowing PPO's speed policy to reach the destination.
