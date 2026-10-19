# Comparative Analysis: Raw RL vs. RL + Safety Supervisor

Direct performance and safety comparison on matching episode seeds under identical environmental conditions.

| Algorithm | Raw Completion | Supervised Completion | Raw Success | Supervised Success | Raw Collision | Supervised Collision | Raw Off-road | Supervised Off-road |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DQN** | 0.0% | 13.3% | 0.0% | 13.3% | 35.0% | 30.0% | 33.3% | 40.0% |
| **PPO** | 5.0% | 30.0% | 5.0% | 30.0% | 38.3% | 23.3% | 46.7% | 10.0% |
| **SAC** | 10.0% | 3.3% | 10.0% | 3.3% | 33.3% | 11.7% | 10.0% | 26.7% |
| **DDPG** | 0.0% | 10.0% | 0.0% | 10.0% | 21.7% | 21.7% | 38.3% | 5.0% |
