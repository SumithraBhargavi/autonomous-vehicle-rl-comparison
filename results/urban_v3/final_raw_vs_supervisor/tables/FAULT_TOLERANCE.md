# Fault-Tolerance Analysis: Sensory Degradation across Algorithms

Conditions: Clean, LiDAR Noise (std=0.15), LiDAR Beam Dropout (p=0.20), Combined Noise + Dropout.

| Mode | Algorithm | Condition | Completion Rate | Success Rate | Route Progress | Collision Rate | Off-road Rate | Reward | Progress Degradation |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RAW | **DQN** | CLEAN | 0.0% | 0.0% | 51.8% | 30.0% | 33.3% | 24.4 | 0.0% |
| RAW | **DQN** | NOISE | 0.0% | 0.0% | 51.4% | 30.0% | 36.7% | 24.6 | 0.7% |
| RAW | **DQN** | DROPOUT | 0.0% | 0.0% | 43.5% | 13.3% | 23.3% | 8.0 | 16.1% |
| RAW | **DQN** | COMBINED | 0.0% | 0.0% | 42.3% | 23.3% | 36.7% | 13.3 | 18.4% |
| RAW | **PPO** | CLEAN | 6.7% | 6.7% | 37.8% | 36.7% | 40.0% | 9.2 | 0.0% |
| RAW | **PPO** | NOISE | 6.7% | 6.7% | 43.5% | 13.3% | 36.7% | 15.0 | -15.2% |
| RAW | **PPO** | DROPOUT | 0.0% | 0.0% | 33.8% | 16.7% | 70.0% | -2.7 | 10.5% |
| RAW | **PPO** | COMBINED | 0.0% | 0.0% | 37.1% | 30.0% | 60.0% | 1.4 | 1.9% |
| RAW | **SAC** | CLEAN | 10.0% | 10.0% | 37.6% | 26.7% | 10.0% | 12.8 | 0.0% |
| RAW | **SAC** | NOISE | 10.0% | 10.0% | 35.6% | 13.3% | 20.0% | -8.6 | 5.4% |
| RAW | **SAC** | DROPOUT | 0.0% | 0.0% | 30.3% | 10.0% | 70.0% | 1.3 | 19.4% |
| RAW | **SAC** | COMBINED | 0.0% | 0.0% | 27.5% | 13.3% | 73.3% | -9.3 | 26.8% |
| RAW | **DDPG** | CLEAN | 0.0% | 0.0% | 29.8% | 16.7% | 40.0% | -0.1 | 0.0% |
| RAW | **DDPG** | NOISE | 0.0% | 0.0% | 29.8% | 33.3% | 33.3% | -6.6 | 0.1% |
| RAW | **DDPG** | DROPOUT | 0.0% | 0.0% | 22.4% | 23.3% | 56.7% | -22.7 | 24.8% |
| RAW | **DDPG** | COMBINED | 0.0% | 0.0% | 21.4% | 6.7% | 56.7% | -20.2 | 28.3% |
| SUPERVISOR | **DQN** | CLEAN | 13.3% | 13.3% | 47.8% | 23.3% | 43.3% | 65.8 | 0.0% |
| SUPERVISOR | **DQN** | NOISE | 6.7% | 6.7% | 41.0% | 26.7% | 46.7% | 47.6 | 14.2% |
| SUPERVISOR | **DQN** | DROPOUT | 13.3% | 13.3% | 42.1% | 6.7% | 6.7% | 52.7 | 11.9% |
| SUPERVISOR | **DQN** | COMBINED | 6.7% | 6.7% | 39.5% | 13.3% | 6.7% | 52.7 | 17.3% |
| SUPERVISOR | **PPO** | CLEAN | 30.0% | 30.0% | 52.8% | 23.3% | 3.3% | 87.3 | 0.0% |
| SUPERVISOR | **PPO** | NOISE | 23.3% | 23.3% | 47.1% | 23.3% | 6.7% | 67.8 | 10.9% |
| SUPERVISOR | **PPO** | DROPOUT | 46.7% | 46.7% | 63.2% | 26.7% | 3.3% | 128.5 | -19.6% |
| SUPERVISOR | **PPO** | COMBINED | 30.0% | 30.0% | 51.0% | 26.7% | 13.3% | 72.7 | 3.5% |
| SUPERVISOR | **SAC** | CLEAN | 3.3% | 3.3% | 34.0% | 13.3% | 23.3% | 16.4 | 0.0% |
| SUPERVISOR | **SAC** | NOISE | 10.0% | 10.0% | 40.3% | 20.0% | 10.0% | 49.6 | -18.5% |
| SUPERVISOR | **SAC** | DROPOUT | 20.0% | 20.0% | 44.3% | 16.7% | 3.3% | 62.0 | -30.2% |
| SUPERVISOR | **SAC** | COMBINED | 20.0% | 20.0% | 42.4% | 20.0% | 6.7% | 51.5 | -24.7% |
| SUPERVISOR | **DDPG** | CLEAN | 10.0% | 10.0% | 35.6% | 26.7% | 0.0% | -6.9 | 0.0% |
| SUPERVISOR | **DDPG** | NOISE | 13.3% | 13.3% | 40.9% | 43.3% | 3.3% | 18.5 | -14.8% |
| SUPERVISOR | **DDPG** | DROPOUT | 13.3% | 13.3% | 47.6% | 33.3% | 6.7% | 43.4 | -33.7% |
| SUPERVISOR | **DDPG** | COMBINED | 16.7% | 16.7% | 49.5% | 30.0% | 10.0% | 55.8 | -38.9% |
