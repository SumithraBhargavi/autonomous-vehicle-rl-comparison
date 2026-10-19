# Complete End-Semester Review Guide: Autonomous Vehicle Control via Deep Reinforcement Learning

**Project Title:** Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control  
**Team / Authors:** Team 14  
**Degree / Program:** B.Tech Capstone Project  
**Target Algorithms:** Deep Q-Network (DQN), Proximal Policy Optimization (PPO), Soft Actor-Critic (SAC), Deep Deterministic Policy Gradient (DDPG)  
**Environment:** Custom 2D Kinematic Urban Simulation (`urban_v3`) with Multi-Modal LiDAR Sensing & Safety Supervisor Shielding  
**Total Validated Evaluations:** 4,560 simulation episodes (1,200 benchmark + 3,360 controlled paired episodes) across 12 frozen checkpoints  
**Status:** 100% Completed, Benchmarked, Statistically Validated, and Overleaf-Ready  

---

## Table of Contents
1. [Executive Summary for Examiners](#1-executive-summary-for-examiners)
2. [Problem Statement, Motivation & Research Questions](#2-problem-statement-motivation--research-questions)
3. [End-to-End System Architecture](#3-end-to-end-system-architecture)
4. [Input Representation, Vehicle Kinematics & State Space](#4-input-representation-vehicle-kinematics--state-space)
5. [Action Space & Reinforcement Learning Formulations](#5-action-space--reinforcement-learning-formulations)
6. [The Reward Function & The Diagnostic "Reward Cliff" Breakthrough](#6-the-reward-function--the-diagnostic-reward-cliff-breakthrough)
7. [The Runtime Safety Supervisor Layer (RL + Supervisor)](#7-the-runtime-safety-supervisor-layer-rl--supervisor)
8. [Training Pipeline & Protocol](#8-training-pipeline--protocol)
9. [Phase 1: Official Held-Out Benchmark Evaluation](#9-phase-1-official-held-out-benchmark-evaluation)
10. [Phase 2: Scientific Controlled Paired Fault Experiment (CRN)](#10-phase-2-scientific-controlled-paired-fault-experiment-crn)
11. [Statistical Methodology & Hypothesis Testing](#11-statistical-methodology--hypothesis-testing)
12. [Key Experimental Results & Synthesis](#12-key-experimental-results--synthesis)
13. [Interactive Visual Demonstration & Telemetry GUI](#13-interactive-visual-demonstration--telemetry-gui)
14. [Project Directory & Deliverables Inventory](#14-project-directory--deliverables-inventory)
15. [Viva Voce & Examiners' Q&A Defense Guide](#15-viva-voce--examiners-qa-defense-guide)

---

## 1. Executive Summary for Examiners

Autonomous ground vehicles operating in urban environments must make real-time steering and throttle decisions based on range sensors (LiDAR). While classical robotics relies on rigid rule-based systems, **Deep Reinforcement Learning (DRL)** offers continuous, adaptive policy learning directly from interaction. However, standard RL literature suffers from two critical oversights:
1. **Idealized Perception Assumption:** Algorithms are trained and evaluated almost exclusively on noise-free, perfect observations. In real-world urban operations, LiDAR sensors suffer from Gaussian atmospheric/electronic noise, multi-path distortion, occlusions, and beam dropouts.
2. **Confounded Evaluations:** Comparisons often evaluate algorithms on randomized episodes where map traffic and initial poses vary, obscuring true algorithmic resilience.

### What We Achieved in This Capstone Project:
- **Built a Complete 2D Urban Driving Simulator (`urban_v3`):** High-fidelity kinematic bicycle model, multi-lane road networks, dynamic traffic vehicles with Intelligent Driver Model (IDM) logic, crossing pedestrians, traffic signals, static obstacles, and raycast 32-beam LiDAR.
- **Trained 4 DRL Paradigms across 3 Random Seeds:** Evaluated Value-Based Discrete (DQN), On-Policy Continuous (PPO), Off-Policy Maximum-Entropy (SAC), and Off-Policy Deterministic (DDPG) over 200,704 steps per run (12 frozen checkpoints).
- **Engineered a Runtime Safety Supervisor:** A deterministic control barrier / runtime shield that intercepts hazardous RL actions, enforcing Time-To-Collision (TTC) braking and corridor adherence without requiring retraining.
- **Conducted Two Rigorous Benchmarks:**
  1. *Comprehensive Held-Out Benchmark (1,200 episodes):* Evaluated RAW RL vs. RL + Safety Supervisor across clean and degraded conditions.
  2. *Scientifically Controlled Paired Experiment (3,360 episodes):* Applied **Common Random Numbers (CRN)** across 20 matched scenarios to deliver bitwise-identical environmental traffic and LiDAR sensor perturbations (Gaussian noise 10–50% and beam dropout 10–50%).
- **Statistically Rigorous Analysis:** Paired differences, 95% bootstrap confidence intervals (1,000 resamples), and Wilcoxon signed-rank non-parametric hypothesis tests.
- **Automated Verification:** Passed all 139 pytest unit/regression tests and executed an automated fairness validation audit (`PASS`).

```
+----------------------------------------------------------------------------------------------------+
|                                    PROJECT MILESTONE TIMELINE                                      |
+----------------------------------------------------------------------------------------------------+
|  1. Simulator & Kinematics     --> 2. Observation & 32-Beam LiDAR --> 3. Reward Cliff Diagnosis    |
|  4. 12-Model Fixed Training    --> 5. Runtime Safety Supervisor   --> 6. Official 1200-Ep Benchmark|
|  7. Overleaf Thesis Report     --> 8. Controlled CRN Experiment   --> 9. Statistical Defense Suite |
+----------------------------------------------------------------------------------------------------+
```

---

## 2. Problem Statement, Motivation & Research Questions

### Problem Statement
Safe urban autonomous driving requires high route completion, low tracking error, and collision avoidance under stochastic dynamic traffic and degraded sensing. Most existing RL studies either test continuous policies without runtime safety bounds or ignore sensor failure dynamics entirely.

### Research Questions
1. **Comparative Algorithm Efficacy:** Which DRL paradigm (DQN, PPO, SAC, DDPG) achieves the highest route completion, velocity, and tracking accuracy in complex 2D urban corridors?
2. **Sensor Fault Tolerance:** How do discrete vs. continuous DRL policies degrade when LiDAR inputs suffer from increasing Gaussian range noise vs. severe beam dropout?
3. **Safety Supervisor Impact:** To what degree can a deterministic runtime safety shield improve completion and eliminate collisions for each algorithm, and how does it interact with sensor faults?
4. **Controlled Resilience:** Under *bitwise-identical* environmental states and sensor-fault realizations, which algorithm degrades most gracefully?

---

## 3. End-to-End System Architecture

The project is structured in five modular decoupled layers:

```mermaid
flowchart TD
    subgraph EnvLayer["1. Urban Simulation Layer (urban_v3)"]
        Map["Map Topology (residential, small_city_block, complex_intersections)"]
        Actors["Dynamic Actors (3 Vehicles, 1 Pedestrian, 1 Obstacle)"]
        Kinematics["Kinematic Bicycle Model (dt=0.1s, L=2.8m)"]
        LiDAR["32-Beam Raycast LiDAR (270 deg FOV, max_range=30m)"]
    end

    subgraph PerturbLayer["2. Sensor Perturbation & CRN Layer"]
        Clean["Clean Readings"]
        Gauss["Gaussian Noise: N(0, sigma^2)"]
        Drop["Beam Dropout: Bernoulli(1-p)"]
        CRN["CRN Deterministic Fault Schedule"]
    end

    subgraph AgentLayer["3. Deep RL Agent Layer"]
        DQN["DQN (Discrete 9-Action Lattice)"]
        PPO["PPO (Continuous Clipped Actor-Critic)"]
        SAC["SAC (Continuous Max-Entropy Actor-Critic)"]
        DDPG["DDPG (Continuous Deterministic Actor-Critic)"]
    end

    subgraph ShieldLayer["4. Runtime Safety Supervisor Layer"]
        TTC["TTC Forward Collision Monitor"]
        Road["Road Boundary & Turning Speed Clamp"]
        Override{"Is Action Safe?"}
        Pass["Accept RL Action (a_exec = a_rl)"]
        Sanitize["Deterministic Override (a_exec = a_sup)"]
    end

    subgraph EvalLayer["5. Evaluation & Statistical Synthesis"]
        RAW_Data["RAW Performance Dataset"]
        SUP_Data["Supervisor Performance Dataset"]
        Bootstrap["95% Bootstrap Confidence Intervals"]
        Wilcoxon["Wilcoxon Signed-Rank Hypothesis Tests"]
        Plots["Publication Figures & LaTeX Tables"]
    end

    EnvLayer --> PerturbLayer
    PerturbLayer --> AgentLayer
    AgentLayer -->|Raw Action Propose| ShieldLayer
    Override -->|Yes| Pass
    Override -->|No| Sanitize
    Pass --> Kinematics
    Sanitize --> Kinematics
    Kinematics --> EvalLayer
```

---

## 4. Input Representation, Vehicle Kinematics & State Space

### Vehicle Kinematic Model
The ego vehicle is modeled using the classical **front-steered kinematic bicycle model** in discrete time ($\Delta t = 0.1\text{ s}$):

$$\begin{aligned}
x_{t+1} &= x_t + v_t \cos(\theta_t + \beta_t) \Delta t \\
y_{t+1} &= y_t + v_t \sin(\theta_t + \beta_t) \Delta t \\
\theta_{t+1} &= \theta_t + \frac{v_t}{L} \sin(\beta_t) \Delta t \\
v_{t+1} &= \text{clip}(v_t + a_t \Delta t, \, 0, \, v_{\max})
\end{aligned}$$

where:
- Wheelbase $L = 2.8\text{ m}$
- Side-slip angle at center of mass: $\beta_t = \arctan\left(\frac{l_r}{L} \tan(\delta_t)\right) \approx \frac{1}{2} \delta_t$
- Steering angle $\delta_t \in [-\pi/6, \pi/6]\text{ rad}$ ($\pm 30^\circ$)
- Maximum forward velocity $v_{\max} = 24.0\text{ m/s}$ ($86.4\text{ km/h}$)

### 44-Dimensional Observation Vector $\mathbf{s}_t \in \mathbb{R}^{44}$
Every timestep, the environment compiles a normalized 44-dimensional continuous feature vector:

| Feature Index Range | Dimension | Semantic Description | Normalization Range |
|:---|:---:|:---|:---:|
| **$\mathbf{s}[0 : 32]$** | 32 | **32-Beam 2D LiDAR Range Scan:** Raycasted across $270^\circ$ FOV from vehicle center, detecting road edges, traffic, pedestrians, and obstacles. | $[0.0, 1.0]$ ($1.0 \equiv 30\text{ m}$) |
| **$\mathbf{s}[32 : 35]$** | 3 | **Ego Dynamics:** Normalized velocity $v/v_{\max}$, angular velocity $\dot{\theta}$, current steering angle $\delta$. | $[-1.0, 1.0]$ |
| **$\mathbf{s}[35 : 39]$** | 4 | **Navigation / Route Tracking:** Lookahead target waypoint relative displacement $(\Delta x, \Delta y)$, heading error $\Delta \theta = \theta_{\text{waypoint}} - \theta$, cross-track error $d_{\text{cte}}$. | $[-1.0, 1.0]$ |
| **$\mathbf{s}[39 : 42]$** | 3 | **Road Geometry:** Local lane curvature $\kappa$, distance to left boundary, distance to right boundary. | $[0.0, 1.0]$ |
| **$\mathbf{s}[42 : 44]$** | 2 | **Traffic & Signal Context:** Distance to nearest lead actor, traffic light state indicator (Green/Yellow/Red). | $[0.0, 1.0]$ |

---

## 5. Action Space & Reinforcement Learning Formulations

### Continuous vs. Discrete Formulations
To ensure fair comparison across RL paradigms:

1. **Continuous Action Space (PPO, SAC, DDPG):**
   - Action vector: $\mathbf{a}_t = [a_{\text{accel}}, a_{\text{steer}}] \in [-1.0, 1.0]^2$
   - Mapped to physical vehicle inputs:
     $$\text{Acceleration } a_t = \begin{cases} a_{\text{accel}} \times 2.5\text{ m/s}^2 & \text{if } a_{\text{accel}} \ge 0 \\ a_{\text{accel}} \times 3.0\text{ m/s}^2 & \text{if } a_{\text{accel}} < 0 \text{ (braking)} \end{cases}$$
     $$\text{Steering rate } \dot{\delta}_t = a_{\text{steer}} \times 0.5\text{ rad/s}$$

2. **Discrete Action Space (DQN):**
   - 9-action discrete lattice designed to cover the full operational driving envelope:
     ```
     Action 0: [ 0.0 m/s^2,  0.00 rad] -> Coast / Maintain
     Action 1: [ 1.5 m/s^2,  0.00 rad] -> Moderate Accelerate Straight
     Action 2: [-2.0 m/s^2,  0.00 rad] -> Moderate Brake Straight
     Action 3: [ 0.8 m/s^2,  0.15 rad] -> Gentle Left Accelerate
     Action 4: [ 0.8 m/s^2, -0.15 rad] -> Gentle Right Accelerate
     Action 5: [ 0.0 m/s^2,  0.35 rad] -> Hard Left Steer
     Action 6: [ 0.0 m/s^2, -0.35 rad] -> Hard Right Steer
     Action 7: [-2.5 m/s^2,  0.25 rad] -> Brake & Avoid Left
     Action 8: [-2.5 m/s^2, -0.25 rad] -> Brake & Avoid Right
     ```

### Algorithmic Foundations

| Algorithm | Paradigm | Action Space | Policy / Value Architecture | Loss Formulation |
|:---|:---:|:---:|:---|:---|
| **DQN** | Value-Based | Discrete (9) | Dual MLP Q-Network: $Q(s, a; \theta)$, Target $Q(s, a; \theta^-)$ | Huber / MSE TD-Loss: $\mathcal{L}(\theta) = \mathbb{E}\left[(r + \gamma \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta))^2\right]$ |
| **PPO** | On-Policy Policy Gradient | Continuous (2D) | Actor-Critic: $\pi_\theta(a|s)$, Value $V_\phi(s)$ | Clipped Surrogate Objective: $\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}\left[\min(r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1\pm\epsilon)\hat{A}_t)\right]$ |
| **SAC** | Off-Policy Actor-Critic | Continuous (2D) | Twin Q-networks + Stochastic Gaussian Policy | Maximum Entropy Objective: $J(\pi) = \mathbb{E}\left[\sum \gamma^t (r_t + \alpha \mathcal{H}(\pi(\cdot|s_t)))\right]$ |
| **DDPG** | Off-Policy Actor-Critic | Continuous (2D) | Deterministic Actor $\mu_\theta(s)$ + Critic $Q_\phi(s, a)$ | Deterministic Policy Gradient: $\nabla_\theta J = \mathbb{E}\left[\nabla_a Q(s, a)|_{a=\mu(s)} \nabla_\theta \mu_\theta(s)\right]$ |

---

## 6. The Reward Function & The Diagnostic "Reward Cliff" Breakthrough

### The Initial Problem: The Local Stall Optimum
During early project development, all trained agents exhibited an unexpected pathology: **the vehicles crept forward slightly, came to a dead stop, and stalled indefinitely until the episode timed out**.

Our rigorous diagnostic investigation traced this directly to the **"Reward Cliff"**:
- Collision penalty: $R_{\text{coll}} = -100.0$
- Off-road penalty: $R_{\text{offroad}} = -50.0$
- Stall timeout penalty: $R_{\text{stall}} = -15.0$ (discounted cumulative return $\approx -10.45$)
- Cruise velocity incentive: $R_{\text{cruise}} = 0.04 \times v$

**Mathematical Explanation:** The agents learned that navigating a narrow street with traffic carried a non-zero probability of hitting an obstacle ($-100$). Because the stall penalty was negligible ($-10.45$), **braking to a dead stop was mathematically superior to attempting to drive**. Stopping was the policy's local optimum.

### The Controlled Reward-Only Fix
Without altering the observation space, action contracts, maps, or physics, we applied a surgical reward recalibration in [`autonomous_rl/environment/urban_environment.py`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/autonomous_rl/environment/urban_environment.py):
1. **Stall timeout penalty:** Increased from $-15.0$ to **$-60.0$**.
2. **Safe forward cruise incentive:** Scaled by over $6\times$, from $0.04 \times v$ to **$0.25 \times v$**.
3. **Collision & Off-road penalties:** Maintained intact at $-100.0$ and $-50.0$.

$$\boxed{R_t = R_{\text{progress}} + 0.25\, v_t - 2.0\, d_{\text{cte}}^2 - 1.0\, |\Delta \theta| + R_{\text{terminal}}}$$

where:
$$R_{\text{terminal}} = \begin{cases} +100.0 & \text{Destination Reached } (\rho \ge 0.98) \\ -100.0 & \text{Collision with Vehicle/Pedestrian/Obstacle} \\ -50.0 & \text{Off-Road Lane Excursion} \\ -60.0 & \text{Stall Timeout } (v < 0.2\text{ m/s for } > 50\text{ steps}) \end{cases}$$

**Result:** The agents immediately broke out of the stall minimum and actively navigated multi-block routes.

---

## 7. The Runtime Safety Supervisor Layer (RL + Supervisor)

Implemented in [`autonomous_rl/supervisor/`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/autonomous_rl/supervisor), the **Urban Navigation Safety Supervisor** is a **runtime shielding layer** (inspired by Control Barrier Functions). 

> **Important Conceptual Note for Viva:** The supervisor is **NOT supervised learning**. It does not train the neural network. It is a deterministic runtime verification filter that operates between the RL policy output and the vehicle actuator.

```
RL Agent Policy -------------> [ Proposed Action a_RL ]
                                         |
                                         v
                               +-------------------+
                               | Safety Supervisor |
                               |  - TTC <= 1.8s    |
                               |  - Road Boundaries|
                               |  - Red Lights     |
                               +-------------------+
                                    |         |
                          Safe Action?       Unsafe Action?
                                    |         |
                                    v         v
                              [ Accept ]   [ Override a_SUP ]
                                    \         /
                                     v       v
                             Vehicle Actuators (a_exec)
```

### Intervention Rules:
1. **Time-To-Collision (TTC) Shield:** Computes relative distance $d_{\text{rel}}$ and approach rate $v_{\text{rel}}$ to the nearest obstacle. If $\text{TTC} = \frac{d_{\text{rel}}}{v_{\text{rel}}} \le 1.8\text{ s}$, it overrides throttle with maximum progressive emergency braking ($a_{\text{exec}} = -3.0\text{ m/s}^2$).
2. **Road Boundary & Turn Shield:** If LiDAR detects lateral road boundary $< 0.8\text{ m}$ or approaching a sharp turn ($|\kappa| > 0.05$) at high speed, it clamps maximum steering angle and enforces speed reduction to $v_{\text{safe}} = \sqrt{\frac{a_{\text{lat,max}}}{|\kappa| + \epsilon}}$.
3. **Telemetry Tracking:** Records `rl_acceptance_rate` and `intervention_rate` on every timestep.

---

## 8. Training Pipeline & Protocol

- **Script:** [`scripts/train_urban_models.py`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/scripts/train_urban_models.py)
- **Training Budget:** 200,704 steps per algorithm per seed ($4\text{ algos} \times 3\text{ seeds} = 12\text{ models} = 2,408,448\text{ total steps}$).
- **Seeds Evaluated:** `101`, `202`, `303` (ensuring multi-seed statistical significance).
- **Checkpoints:** Frozen and hashed with SHA-256 in [`models/urban_v3/runs/urban_v3_final_reward_fixed/`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/models/urban_v3/runs/urban_v3_final_reward_fixed).
- **Execution Performance:** Optimized using vectorized road indexing and spatial hashing, achieving $\approx 221\text{ SPS}$ (Steps Per Second).

---

## 9. Phase 1: Official Held-Out Benchmark Evaluation

Conducted across 1,200 episodes in [`results/urban_v3/final_raw_vs_supervisor/`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/results/urban_v3/final_raw_vs_supervisor):
- **240 RAW Baseline Episodes:** Evaluated agents with supervisor disabled.
- **240 Supervisor Baseline Episodes:** Evaluated agents with supervisor enabled.
- **960 Fault-Tolerance Episodes:** Evaluated under clean, Gaussian noise, beam dropout, and combined faults across three maps (`small_city_block`, `complex_intersections`, `residential`).

### Key Milestone Deliverables:
- **Comprehensive Overleaf LaTeX Thesis Project:** Created self-contained ZIP archive [`RL_Final_Project_Report_Team_14_Overleaf.zip`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/RL_Final_Project_Report_Team_14_Overleaf.zip) and compiled PDF [`RL_Final_Project_Report_Team_14.pdf`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/RL_Final_Project_Report_Team_14.pdf).
- Curated to 8 high-impact figures in the main report to prevent examiner fatigue.

---

## 10. Phase 2: Scientific Controlled Paired Fault Experiment (CRN)

To eliminate environmental variance and isolate algorithmic sensor fault tolerance, we designed and executed the **Controlled Paired Experiment**:

### The Common Random Numbers (CRN) Principle
Under standard testing, DQN might face an easy scenario while PPO faces a pedestrian stepping directly into its path. In our controlled experiment:
$$\text{Scenario}(\text{DQN}, s, f, t) \equiv \text{Scenario}(\text{PPO}, s, f, t) \equiv \text{Scenario}(\text{SAC}, s, f, t) \equiv \text{Scenario}(\text{DDPG}, s, f, t)$$

1. **Pre-Generated Fault Vectors:** Before running, 140 deterministic perturbation schedules were generated:
   - Gaussian Noise: $\mathbf{N} \sim \mathcal{N}(0, \sigma^2)$ of shape $(350\text{ steps}, 32\text{ beams})$.
   - Beam Dropout: Boolean mask $\mathbf{M} \sim \text{Bernoulli}(1 - p)$ of shape $(350\text{ steps}, 32\text{ beams})$.
2. **Environment Injection:** Handled through `set_fault_schedule()` in [`UrbanDrivingEnv`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/autonomous_rl/environment/urban_environment.py).
3. **Execution Scale:** 3,360 total episodes ($2\text{ modes} \times 4\text{ algos} \times 3\text{ seeds} \times 20\text{ scenarios} \times 7\text{ conditions}$) completed in 22 minutes using 8 parallel worker processes.
4. **Validation:** Automated fairness audit in [`scripts/validate_controlled_comparison.py`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/scripts/validate_controlled_comparison.py) returned `PASS`.

---

## 11. Statistical Methodology & Hypothesis Testing

Every comparison in this study follows rigorous statistical testing standards:

1. **Paired Difference:**
   $$D_i = \text{Metric}(A, i) - \text{Metric}(B, i), \quad i \in \{1, \dots, N\}, \, N = 60$$
2. **95% Bootstrap Confidence Interval:**
   Constructed via 1,000 paired resamples with replacement of the difference vector $(D_1, \dots, D_N)$. A difference is statistically non-zero if the interval does not bracket zero.
3. **Wilcoxon Signed-Rank Test:**
   Non-parametric paired test of $H_0: \text{Median}(D_i) = 0$. Reported with test statistic $W$ and two-sided asymptotic $p$-value (significant at $\alpha = 0.05$).
4. **Degradation Definitions:**
   - Absolute: $\Delta \text{PP} = (\rho_{\text{clean}} - \rho_{\text{fault}}) \times 100$ (Percentage points)
   - Relative: $\text{Deg}_{\text{rel}} = \frac{\rho_{\text{clean}} - \rho_{\text{fault}}}{\rho_{\text{clean}}} \times 100\%$

---

## 12. Key Experimental Results & Synthesis

### Measured Summary Across All Fault Severities ($N = 60$ episodes per cell)

#### RAW RL Performance (No Supervisor):
| Fault Condition | DQN Progress | PPO Progress | SAC Progress | DDPG Progress | Top Performer |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Clean Baseline** | **48.2%** | 35.0% | 36.5% | 27.5% | **DQN** ($+13.1$ pp vs PPO, $p = 0.0088$) |
| **Noise 10** ($\sigma=0.035$) | **47.5%** | 44.3% | 35.9% | 28.9% | **Statistical Tie (DQN & PPO)** ($p=0.866$) |
| **Noise 25** ($\sigma=0.0875$) | **52.7%** | 43.5% | 30.6% | 25.5% | **DQN** ($+22.1$ pp vs SAC, $p < 10^{-6}$) |
| **Noise 50** ($\sigma=0.175$) | **45.9%** | 37.2% | 26.7% | 27.7% | **DQN** ($+18.2$ pp vs DDPG, $p = 0.0022$) |
| **Dropout 10** ($p=0.10$) | 41.8% | **42.5%** | 27.6% | 21.1% | **Statistical Tie (PPO & DQN)** ($p=0.306$) |
| **Dropout 25** ($p=0.25$) | **41.5%** | 38.5% | 24.1% | 16.9% | **Statistical Tie (DQN & PPO)** ($p=0.982$) |
| **Dropout 50** ($p=0.50$) | **31.2%** | 29.6% | 10.0% | 11.6% | **Statistical Tie (DQN & PPO)** ($p=0.418$) |

#### RL + Safety Supervisor Performance:
| Fault Condition | DQN Progress | PPO Progress | SAC Progress | DDPG Progress | Top Performer |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Clean Baseline** | 51.1% | **55.6%** (30.0% comp) | 32.2% | 36.1% | **PPO** |
| **Noise 10** | 44.0% | **50.3%** (26.7% comp) | 37.5% | 48.9% | **PPO** |
| **Noise 25** | **49.4%** | 47.7% (26.7% comp) | 38.8% | 44.7% | **Statistical Tie (DQN & PPO)** |
| **Noise 50** | 47.7% | **48.0%** (23.3% comp) | 36.9% | 47.1% | **PPO & DQN** |
| **Dropout 10** | 39.3% | **52.0%** (26.7% comp) | 38.1% | 44.0% | **PPO** |
| **Dropout 25** | 42.1% | **52.3%** (33.3% comp) | 37.7% | 49.2% | **PPO** |
| **Dropout 50** | 35.6% | **56.4%** (35.0% comp) | 40.0% | 46.9% | **PPO** |

### Core Scientific Takeaways:
1. **Discrete Action Quantization as an Inherent Filter:** In RAW mode, DQN achieves the highest absolute route progress under noise and dropout. Discretizing action choices into 9 distinct physical primitives prevents high-frequency sensor noise from translating into erratic steering oscillations.
2. **Catastrophic Collapse of Continuous Off-Policy Baselines (SAC & DDPG):** Under 50% beam dropout, SAC and DDPG collapse to $10.0\%$ and $11.6\%$ route progress, with off-road rates reaching $98.3\%$. Missing range beams cause continuous actor networks to extrapolate erratic unbounded steering angles.
3. **PPO's Synergy with Safety Supervisor:** While PPO achieves moderate RAW progress (35.0%), its forward velocity intent combined with the Safety Supervisor's steering filter produces the **highest overall performance** ($50.3\%$ to $56.4\%$ progress, $35.0\%$ completion). The supervisor acts as a safe-steering shield, letting PPO's speed policy drive the vehicle to the goal.

---

## 13. Interactive Visual Demonstration & Telemetry GUI

To showcase the trained models during live presentations, we developed [`scripts/urban_visual_demo.py`](file:///c:/Users/SUMITHRA/OneDrive/Documents/RL%20Project/scripts/urban_visual_demo.py):
- **Multi-Map Selector:** Switch between `small_city_block`, `complex_intersections`, and `residential`.
- **Algorithm Switcher:** Toggle live between DQN, PPO, SAC, and DDPG checkpoints.
- **Supervisor Toggle:** Press `S` to toggle the Safety Supervisor in real-time, instantly demonstrating the difference between raw unconstrained driving and supervisor-shielded navigation.
- **Sensor Fault Toggles:** Inject live Gaussian noise or beam dropout to visualize how LiDAR rays and the vehicle react.
- **Heads-Up Telemetry Display:** Real-time speed gauge, steering indicator, cross-track error, collision alert, and supervisor intervention badge.

```bash
# Launch interactive visual demonstration:
.\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py --presentation --map residential
```

---

## 14. Project Directory & Deliverables Inventory

```
RL Project/
│
├── CONTROLLED_FAULT_COMPARISON_REPORT.md      <-- Comprehensive scientific report on the CRN experiment
├── PROJECT_COMPLETE_END_SEM_REVIEW_GUIDE.md    <-- This comprehensive review guide
├── RL_Final_Project_Report_Team_14.pdf         <-- Compiled Overleaf project thesis report
├── RL_Final_Project_Report_Team_14_Overleaf.zip<-- Complete Overleaf uploadable LaTeX project
│
├── autonomous_rl/                             <-- Core modular Python package
│   ├── environment/                           <-- Simulator, kinematics, LiDAR, traffic, maps
│   │   ├── urban_environment.py               <-- Main Gymnasium environment + CRN schedule hook
│   │   ├── urban_entities.py                  <-- Vehicles (IDM), pedestrians, obstacles
│   │   ├── urban_map.py                       <-- Road topologies and lane centerlines
│   │   └── track.py                           <-- Route planning and waypoint interpolation
│   ├── supervisor/                            <-- Runtime Safety Supervisor (TTC, boundary shield)
│   └── agents/                                <-- SB3 agent wrappers and registry
│
├── models/urban_v3/runs/urban_v3_final_reward_fixed/  <-- 12 frozen checkpoints (READ-ONLY)
│   ├── dqn/ (seeds 101, 202, 303)
│   ├── ppo/ (seeds 101, 202, 303)
│   ├── sac/ (seeds 101, 202, 303)
│   └── ddpg/ (seeds 101, 202, 303)
│
├── results/urban_v3/
│   ├── final_raw_vs_supervisor/               <-- 1,200-episode official held-out benchmark
│   └── controlled_fault_comparison/           <-- 3,360-episode controlled paired CRN experiment
│       ├── scenario_manifest.csv              <-- 20 matched scenario specifications
│       ├── controlled_paired_episode_results.csv <-- Raw 3,360 episode records
│       ├── controlled_paired_summary.csv      <-- Aggregated condition means & stds
│       ├── fault_degradation_by_algorithm.csv <-- Matched clean-vs-fault degradation rows
│       ├── pairwise_algorithm_comparison.csv  <-- Head-to-head bootstrap 95% CIs
│       ├── statistical_comparison.csv         <-- Wilcoxon signed-rank test statistics
│       ├── figures/                           <-- 12 publication-quality 300 DPI figures
│       └── tables/                            <-- Ready-to-use LaTeX tables
│
├── scripts/
│   ├── run_controlled_fault_comparison.py     <-- Multi-core parallel CRN experiment runner
│   ├── validate_controlled_comparison.py      <-- Automated fairness audit script (PASS)
│   ├── urban_visual_demo.py                   <-- Interactive Tkinter GUI demo with HUD
│   └── train_urban_models.py                  <-- 12-model training orchestrator
│
└── tests/                                     <-- Complete pytest suite (139 tests passing)
```

---

## 15. Viva Voce & Examiners' Q&A Defense Guide

### Q1: Why did you choose these four specific RL algorithms?
**Answer:** They systematically span the two primary architectural axes of modern Deep RL:
- **Value-Based vs. Policy-Gradient:** DQN learns action-value functions directly via Q-learning; PPO, SAC, and DDPG optimize parameterized policies.
- **Discrete vs. Continuous Actions:** DQN uses a discrete action lattice; PPO, SAC, and DDPG output continuous 2D steering and acceleration commands.
- **On-Policy vs. Off-Policy:** PPO is on-policy with clipped trust regions; SAC and DDPG are off-policy sample-efficient replay-buffer methods. SAC adds maximum-entropy exploration.

### Q2: What was the "Reward Cliff" and how did you resolve it?
**Answer:** Early agents stalled because the stall penalty was $-15.0$ (discounted cumulative return $\approx -10.45$), while collisions carried $-100.0$. The agents discovered that coming to a dead stop was a local optimum compared to risking a collision. We raised the stall penalty to $-60.0$ and boosted the forward cruise incentive from $0.04 \times v$ to $0.25 \times v$. This shifted the value landscape so that forward progress dominated stopping, successfully training agents to complete multi-block corridors.

### Q3: What is the Safety Supervisor, and is it supervised learning?
**Answer:** It is **NOT supervised learning**. It is a deterministic runtime verification shield operating between policy output and vehicle actuation. It evaluates Time-To-Collision (TTC $\le 1.8\text{ s}$) and road boundary adherence. If the RL action is safe, it executes unchanged; if unsafe, the supervisor sanitizes the action via emergency deceleration or steering correction. The RL models are completely frozen during evaluation; no network weights are updated.

### Q4: Why did DQN outperform continuous actor-critic methods under LiDAR noise?
**Answer:** Continuous actor-critic models (SAC, DDPG) compute continuous steering angles through non-linear MLP layers. When range beams fluctuate with Gaussian noise or drop to zero, small sensor perturbations induce high-frequency steering jitter, causing boundary excursions. In contrast, DQN chooses from 9 discrete physical action primitives. This action quantization acts as an inherent low-pass filter, preventing noisy LiDAR signals from translating into micro-steering chatter.

### Q5: What are Common Random Numbers (CRN) and why are they critical?
**Answer:** In standard evaluations, comparing algorithms on independently seeded episodes introduces confounding variance (e.g., DQN might face an empty street while PPO encounters a jaywalking pedestrian). With Common Random Numbers, every algorithm is evaluated on the exact same scenario, traffic trajectories, initial velocities, and bitwise-identical LiDAR noise vectors at step $t$. Any observed performance difference is strictly attributable to algorithmic policy quality.

### Q6: How did you ensure statistical validity in your comparisons?
**Answer:** We evaluated 3 independent training seeds (`101`, `202`, `303`) across 20 matched scenarios and 7 conditions, yielding $N = 60$ paired episodes per cell. Rather than comparing simple sample averages, we computed **paired differences**, estimated **95% confidence intervals via 1,000 bootstrap resamples**, and conducted **two-sided Wilcoxon signed-rank non-parametric hypothesis tests**, explicitly reporting when differences were statistically significant versus statistical ties.

---

*End of Review Guide — Capstone Project Team 14.*
