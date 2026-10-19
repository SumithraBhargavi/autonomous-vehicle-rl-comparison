# Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control

## Project overview

This project studies how four reinforcement learning algorithms behave in the same 2D autonomous-driving task when LiDAR-style observations are degraded by noise and beam dropout:

- DQN
- PPO
- SAC
- DDPG

The environment now uses a deterministic, kinematic bicycle model with multiple road geometries, configurable road friction, dynamic traffic, LiDAR-based perception, and controlled sensor degradation. It is designed to support a real research question while remaining computationally efficient enough for iterative RL development.

## Research question

How do DQN, PPO, SAC, and DDPG differ in driving performance and robustness when the vehicle's LiDAR-style observations are degraded by Gaussian noise and beam dropout?

## Environment model

The vehicle is modeled with a simplified bicycle model that updates pose, heading, speed, and steering using a deterministic kinematic update:

- x_{t+1} = x_t + v cos(theta) dt
- y_{t+1} = y_t + v sin(theta) dt
- theta_{t+1} = theta_t + (v / L) tan(delta) dt

The project supports multiple track layouts: TRACK_01 through TRACK_05. The simulator includes road boundaries, centerline tracking, off-road detection, lap progress, and optional dynamic obstacles. This is intentionally not a full vehicle-dynamics engine; it is a research-appropriate, compact simulation for perception/control studies.

## Road friction and vehicle dynamics

The vehicle model is configurable through `VehicleConfig` and supports:

- x, y, heading, velocity, acceleration
- steering angle and wheelbase
- maximum steering and acceleration limits
- braking and deceleration
- drag, rolling resistance, and road friction

The road condition supports:

- NORMAL: friction = 1.0
- REDUCED_FRICTION: friction = 0.55

These coefficients are documented explicitly and are treated as simplified control-affecting parameters rather than a realistic tire model.

## Track library

The track library is configurable and includes:

- TRACK_01: low-curvature training track
- TRACK_02: medium-curvature training track
- TRACK_03: high-curvature training track
- TRACK_04: validation track with more varied geometry
- TRACK_05: unseen test track for generalization

Training, validation, and test tracks are explicitly separated via configuration and tracked by ID in results and evaluation metadata.

## LiDAR and perception

The LiDAR sensor is configurable in the following dimensions:

- beam count: 32, 64, 128
- field of view: configurable radians
- maximum range: configurable
- road-geometry and obstacle raycasting from real geometry

The observation contains normalized LiDAR distances plus the following ego state features:

- normalized speed
- steering normalization
- cross-track error signal
- heading-error signal
- progress signal

The agent does not receive privileged perfect state; it receives sensor-derived and ego-state information consistent with a partially observed autonomous-driving task.

## Action space

The base environment uses continuous actions:

- steering in [-1, 1]
- throttle in [0, 1]

DQN uses a documented discretization of the same control space. The map is:

- 7 steering bins
- 5 throttle bins
- 35 discrete actions total

## Reward and safety metrics

The reward uses a centralized configuration and includes progress, centerline adherence, speed, stability, collision penalties, off-road penalties, and lap bonuses. The environment also logs safety metrics separately, including collision, off-road events, CTE, speed, steering variation, and lap completion.

## Sensor degradation experiments

The project supports the required experimental conditions:

- Gaussian noise: 0%, 10%, 25%, 50%
- Beam dropout: 0%, 10%, 25%, 50%
- optional bias, outlier, temporal failure, and sector dropout extensions

The core benchmark remains aligned to the project specification by keeping degradation modular and not forcing optional modes into the main evaluation stack.

## Scenario generation

Each episode can vary the track, speed, backoff from centerline, traffic density, friction mode, and degradation configuration. The scenario metadata is reproducible from the seed and track ID and is saved with evaluation results.

## Visual demo

A demonstration script is available:

python scripts/visual_demo.py

This produces a visualization of the vehicle, track, LiDAR rays, and degradation examples.

## Setup

1. Create a virtual environment.
2. Install dependencies:

   python -m pip install --break-system-packages -r requirements.txt

3. Run tests:

   python -m pytest -q

4. Run the environment smoke check:

   python scripts/visual_demo.py

5. Run a short algorithm smoke test without launching the large benchmark:

   python -c "from stable_baselines3 import DQN, PPO, SAC, DDPG; ..."

## Reproducibility and benchmarking gate

Each run uses explicit seeds, explicit track IDs, and configuration snapshots. The project keeps a clear split between train, validation, and final unseen-track evaluation. Full benchmark training is intentionally gated behind the audit and environment-quality checks.

## Notes

This project is designed as a research-grade RL benchmark scaffold with modular extensions. It is computationally lightweight enough for fast iteration and realistic enough to test degraded-perception driving behavior without resorting to a full vehicle physics engine.
