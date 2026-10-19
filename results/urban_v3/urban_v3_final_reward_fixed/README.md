# Urban v3 experiment `urban_v3_final_reward_fixed`

Training CSVs are append-only and flushed while each run is active. The original benchmark and FINAL_EXPERIMENT_CONTRACT.md are not used as output paths.

Reproduce training with:

```powershell
.\.venv-urban312\Scripts\python.exe scripts\train_urban_models.py --algorithms dqn ppo sac ddpg --seeds 101 202 303 --timesteps 200704 --device auto --checkpoint-interval 10000 --eval-interval 200704 --eval-episodes 3 --run-id urban_v3_final_reward_fixed
```

After training, the runner invokes `scripts/urban_v3_results.py` to evaluate the fixed held-out matrix and create comparison tables and figures. New experiments must use unique run IDs; use `--continue-run` only to add planned, not-yet-started seeds to this experiment, or `--resume` to continue one seed from its checkpoint.
