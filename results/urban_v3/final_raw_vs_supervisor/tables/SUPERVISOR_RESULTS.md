# RL + Safety Supervisor Evaluation Results

Evaluated on identical rich residential urban scenario with safety supervisor active across 3 random seeds (101, 202, 303) and 20 evaluation episodes per seed (60 episodes per algorithm; 240 episodes total).

| Algorithm | Completion | Success | Route Progress | Collision | Off-road | Avg Speed | Reward | RL Acceptance | Intervention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DQN** | 13.3% ± 15.5% | 13.3% ± 15.5% | 51.1% ± 20.0% | 30.0% ± 26.8% | 40.0% ± 35.6% | 5.62 ± 0.70 | 66.9 ± 50.4 | 39.6% ± 10.2% | 60.4% ± 10.2% |
| **PPO** | 30.0% ± 4.1% | 30.0% ± 4.1% | 55.6% ± 5.3% | 23.3% ± 22.5% | 10.0% ± 4.1% | 4.55 ± 2.81 | 91.4 ± 3.1 | 9.5% ± 4.6% | 90.5% ± 4.6% |
| **SAC** | 3.3% ± 4.7% | 3.3% ± 4.7% | 32.2% ± 2.7% | 11.7% ± 9.4% | 26.7% ± 27.2% | 2.71 ± 1.99 | 4.0 ± 9.5 | 14.4% ± 8.5% | 85.6% ± 8.5% |
| **DDPG** | 10.0% ± 14.1% | 10.0% ± 14.1% | 36.1% ± 15.5% | 21.7% ± 27.2% | 5.0% ± 4.1% | 3.51 ± 3.52 | -11.1 ± 63.1 | 5.8% ± 3.1% | 94.2% ± 3.1% |
