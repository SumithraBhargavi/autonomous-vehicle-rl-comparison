# Faculty Viva & Defense Guide: How to Handle Live Training Requests

**Project Title:** Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control  
**Team:** Team 14  
**Master Script:** `scripts/train_urban_models.py`  
**Execution Environment:** Python 3.12 (`.venv-urban312`)  

---

## 1. What the Faculty is Really Testing

When examiners ask: *"Train this model in front of me right now"*, they are testing two specific things:
1. **Code Authenticity:** Did you write and understand this training codebase, or did you just download pre-computed weights from the internet?
2. **Parameterization & Command Ownership:** Do you know how to configure, run, and inspect your own training loop?

### ⚠️ Common Mistake: Never Just Say "It's Not Possible"
* **Wrong Response:** *"Sir/Ma'am, it takes 24 hours, so we cannot run it."*  
  *(Examiners will assume you don't know how the training script works or are hiding something.)*
* **Correct Professional Response:**  
  > *"Sir/Ma'am, for our formal research paper, we trained 12 separate models (4 algorithms across 3 seeds) for 200,704 steps each to guarantee statistical convergence. Training all 12 models took several hours.  
  > However, our training pipeline is fully modular and parameterized. I can run our production training pipeline right now for any single algorithm (DQN, PPO, SAC, or DDPG) with a reduced step budget (2,000 to 5,000 steps). It will initialize the 50-dimensional urban environment, train live on the GPU, display the loss and reward progress bar, and save the new weights in under 30 seconds!"*

---

## 2. Live Training Commands & Scenarios

### Scenario A: Fast Live Demonstration (30 Seconds, 5,000 Steps)
Use this when the faculty asks to see **one model train live**.

```powershell
.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py `
  --algorithms dqn `
  --seeds 101 `
  --timesteps 5000 `
  --checkpoint-interval 2500 `
  --eval-interval 2500 `
  --eval-episodes 3 `
  --device auto `
  --run-id live_faculty_demo
```

#### What Happens On Screen (Point This Out to the Faculty):
1. **Environment Setup:** Loads `UrbanDrivingEnv` with the **50-dimensional observation vector** (32 LiDAR rays + 18 vehicle/navigation features).
2. **Policy Network:** Initializes the PyTorch MLP actor-critic network ($2$ hidden layers of $[256, 256]$).
3. **Training Loop & Speed:** Prints a live progress bar at approximately **200–220 Steps Per Second (SPS)** on your RTX 3050 GPU.
4. **Evaluation & Checkpointing:** At step 2,500 and step 5,000, it evaluates validation episodes and saves checkpoints.
5. **Execution Time:** **~25 to 30 seconds total**.

#### Where the Outputs are Saved:
* **Model Weights:** `models/urban_v3/runs/live_faculty_demo/dqn/seed_101/model_final.zip`
* **Configuration:** `models/urban_v3/runs/live_faculty_demo/dqn/seed_101/training_config.json`
* **Live CSV Metrics:** `results/urban_v3/live_faculty_demo/training_metrics.csv`

---

### Scenario B: "Reduce the Size / Steps and Show Me Right Now" (10 Seconds, 2,048 Steps)
If the faculty specifically asks to **reduce the complexity, size, or time**:

```powershell
.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py `
  --algorithms dqn `
  --seeds 101 `
  --timesteps 2048 `
  --checkpoint-interval 2048 `
  --eval-interval 2048 `
  --eval-episodes 3 `
  --maps small_city_block `
  --device auto `
  --run-id micro_train_demo
```

#### Why This is Fast (~10–12 Seconds):
* `--timesteps 2048`: Scaled down from 200,704 steps to exactly 2,048 steps.
* `--maps small_city_block`: Uses only one single-grid road topology instead of all 3 maps.
* Completes in **~10 seconds**, cleanly proving the entire pipeline works.

---

### Scenario C: Faculty Asks to Train a Continuous Policy (PPO, SAC, or DDPG)
If the examiner says: *"DQN is discrete. Show me training for a continuous actor-critic model like PPO or SAC"*:

```powershell
# For PPO:
.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py `
  --algorithms ppo `
  --seeds 101 `
  --timesteps 4096 `
  --checkpoint-interval 2048 `
  --eval-interval 2048 `
  --eval-episodes 3 `
  --device auto `
  --run-id live_ppo_demo

# For SAC:
.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py `
  --algorithms sac `
  --seeds 101 `
  --timesteps 4096 `
  --checkpoint-interval 2048 `
  --eval-interval 2048 `
  --eval-episodes 3 `
  --device auto `
  --run-id live_sac_demo
```

#### Theoretical Defense to Tell the Faculty:
> *"DQN outputs discrete action lattice commands (7 steering bins $\times$ 6 longitudinal commands), whereas PPO and SAC output continuous 2D vectors $[\delta_{\text{steer}}, a_{\text{long}}] \in [-1, 1]^2$ controlling continuous front-wheel angle and throttle/braking directly."*

---

### Scenario D: The Grand Finale — Load Your Newly Trained Model Into the GUI Demo
Immediately after running Scenario A or B, show the complete closed loop by visualizing the newly trained weights:

```powershell
.\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py `
  --algorithm dqn `
  --checkpoint models/urban_v3/runs/live_faculty_demo/dqn/seed_101/model_final.zip `
  --map small_city_block
```

#### What This Proves:
1. You trained a model live from scratch.
2. The model weights were written to `model_final.zip`.
3. The visual GUI loaded that newly created file and is now driving the car in the simulation!

---

### Scenario E: If the Faculty Insists on the FULL 200,704-Step Run
If the examiner says: *"No, I want you to run the full training with 200k steps"*:

```powershell
.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py `
  --algorithms dqn `
  --seeds 101 `
  --timesteps 200704 `
  --device auto `
  --run-id full_live_run
```

#### What to Say:
> *"Certainly, sir/ma'am. On our NVIDIA RTX 3050 GPU, one single model takes approximately 15 minutes to run through all 200,704 steps at ~220 steps per second. I have started the full run in this terminal right now. We can leave it running in the background while we proceed with the other questions and visual demonstration!"*

---

## 3. Quick Copy-Paste Command Cheat Sheet

| Need | Command | Time |
| :--- | :--- | :---: |
| **Quick Live Train (DQN)** | `.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py --algorithms dqn --seeds 101 --timesteps 5000 --checkpoint-interval 2500 --eval-interval 2500 --eval-episodes 3 --device auto --run-id demo_dqn` | **~25s** |
| **Ultra-Fast 1-Map (10s)** | `.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py --algorithms dqn --seeds 101 --timesteps 2048 --checkpoint-interval 2048 --eval-interval 2048 --eval-episodes 3 --maps small_city_block --device auto --run-id micro_demo` | **~10s** |
| **Continuous Model (PPO)** | `.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py --algorithms ppo --seeds 101 --timesteps 4096 --checkpoint-interval 2048 --eval-interval 2048 --eval-episodes 3 --device auto --run-id demo_ppo` | **~20s** |
| **Load Newly Trained Model** | `.\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py --algorithm dqn --checkpoint models/urban_v3/runs/demo_dqn/dqn/seed_101/model_final.zip --map small_city_block` | **Instant** |
| **Full Converged Run** | `.\.venv-urban312\Scripts\python.exe scripts/train_urban_models.py --algorithms dqn --seeds 101 --timesteps 200704 --device auto --run-id full_run` | **~15 min** |

---

## 4. Key Questions Examiners Might Ask During Live Training

### Q1: "Why did you use `--run-id`?"
* **Answer:** *"The script enforces unique run directories to prevent accidentally overwriting our existing benchmark models stored in `models/urban_v3/runs/urban_v3_final_reward_fixed/`. Every experiment has strict cryptographic provenance."*

### Q2: "Is the Safety Supervisor active while this is training?"
* **Answer:** *"No. Reinforcement learning policies must train independently without supervisor intervention so the actor experiences the true environmental reward dynamics and collision penalties. The Safety Supervisor is applied as a runtime verification filter strictly during deployment/evaluation."*

### Q3: "What is the observation dimension being fed into the neural network?"
* **Answer:** *"50 dimensions: 32 LiDAR range beams covering a 270° field of view, plus 18 vehicle telemetry and environmental features (speed, steering angle, cross-track error, heading error, traffic signals, and pedestrian proximity)."*
