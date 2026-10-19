# Raw Deep Reinforcement Learning Evaluation Results

Evaluated on identical rich residential urban scenario with zero supervisor assistance across 3 random seeds (101, 202, 303) and 20 evaluation episodes per seed (60 episodes per algorithm; 240 episodes total).

| Algorithm | Completion Rate | Success Rate | Route Progress | Collision Rate | Off-road Rate | Avg Speed (m/s) | Episode Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DQN** | 0.0% ± 0.0% | 0.0% ± 0.0% | 48.2% ± 9.5% | 35.0% ± 25.5% | 33.3% ± 33.2% | 7.71 ± 1.25 | 16.8 ± 5.2 |
| **PPO** | 5.0% ± 7.1% | 5.0% ± 7.1% | 35.0% ± 8.2% | 38.3% ± 43.7% | 46.7% ± 36.8% | 6.64 ± 1.86 | -2.1 ± 37.9 |
| **SAC** | 10.0% ± 14.1% | 10.0% ± 14.1% | 36.5% ± 11.2% | 33.3% ± 23.6% | 10.0% ± 8.2% | 4.51 ± 3.27 | 9.4 ± 38.5 |
| **DDPG** | 0.0% ± 0.0% | 0.0% ± 0.0% | 27.5% ± 19.5% | 21.7% ± 27.2% | 38.3% ± 43.7% | 4.38 ± 2.24 | -7.2 ± 22.5 |
