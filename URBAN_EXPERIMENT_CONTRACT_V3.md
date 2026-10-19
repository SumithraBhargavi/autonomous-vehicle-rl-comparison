# Urban experiment contract v3

This contract applies to new urban training, validation, evaluation, and demo checkpoints. It does not change the original benchmark or the saved urban v2 checkpoints. Urban v2 checkpoints are incompatible and must not be loaded into the v3 environment.

## Version and observations

- Environment and observation contract: `urban_v3`.
- Observation width: 50 float32 values (32 LiDAR beams and 18 state/navigation features).
- New run output root: `models/urban_v3/runs/<unique-run-id>/`.
- New checkpoints must carry `environment_contract_version`, `observation_contract_version`, and action contract metadata.

## Continuous actions: PPO, SAC, DDPG

The action space is `Box([-1, -1], [1, 1], shape=(2,))`:

- `action[0]`: steering, where -1 is full left and +1 is full right.
- `action[1]`: signed longitudinal command. The continuous piecewise-linear mapping is `throttle=max(command, 0)` and `brake=max(-command, 0)`. Thus -1 is full brake, 0 coasts, and +1 is full throttle. Intermediate magnitudes map linearly to the corresponding pedal.

PPO uses an unsquashed Gaussian policy whose sampled actions are clipped to the declared symmetric Box by Stable-Baselines3. Symmetric bounds prevent negative longitudinal samples from being clipped to a one-sided full-brake boundary. SAC and DDPG use squashed policies: Stable-Baselines3 maps their normalized `[-1, 1]` outputs into the environment Box. Since both Box dimensions are `[-1, 1]`, this scaling preserves the normalized values. The environment then applies the same signed decoder for all three algorithms.

## Discrete action: DQN

DQN remains `Discrete(42)`. It is the Cartesian product of 7 steering bins `[-1, -2/3, -1/3, 0, 1/3, 2/3, 1]` and 6 longitudinal commands `[0, 0.1, 0.2, 0.45, 0.7, 1]`, with steering as the outer loop. Each steering row contains full brake (0), half brake (0.1), coast (0.2), 31.25% throttle (0.45), 62.5% throttle (0.7), and full throttle (1). The existing mapping is preserved, but v2 checkpoints are still rejected because environment and reward behavior changed.

## Safety and reward

The local safety controller may steer around a hazard and brakes when the hazard is inside the forward stopping envelope and overlaps the ego vehicle's lateral path. It does not brake solely because an object is nearby or in a broad forward cone. Traffic signal behavior remains part of the shared environment. Each step records the policy action, final controls, override names, and override reason.

The demo showcase parked car is off by default and can only be added with `--showcase-obstacle`. The demo's configured obstacle count defaults to zero.

The reward retains its existing progress, alignment, speed, destination, collision, off-road, pedestrian, and signal terms. It adds a bounded `-0.02` time cost for a no-progress step unless a safety event or terminal condition justifies stopping. It adds a bounded `-0.02 * applied_brake` penalty when policy braking is unnecessary; safety-controlled braking is exempt. A previous broad destination-proximity exemption (within 18 m) disabled speed and movement incentives even before the vehicle reached the destination; this was removed. Destination-speed shaping still encourages slowing near the actual route endpoint. Reward magnitudes are covered by component tests and remain subject to fresh v3 evaluation before research claims.

## Reproduction

Do not resume v2 checkpoints. Create a fresh unique run under the v3 root with `scripts/train_urban_models.py` only after separate approval to train. This implementation task does not start training.
