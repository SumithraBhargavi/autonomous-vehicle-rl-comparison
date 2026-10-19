# Urban v3 comparative results

Run ID: `urban_v3_final_reward_fixed`. Held-out matrix status: **completed**.

The original benchmark is historical/reference data; these rows come from the separate urban_v3 training and held-out evaluation. Completion and rates are arithmetic episode means; continuous entries show mean ± sample standard deviation across evaluated episodes. Missing/incomplete measurements are left blank and are not treated as zero.

Robustness formula: completion and route-progress degradation = `(clean mean − degraded mean) / clean mean × 100`; reward degradation = `(clean mean − degraded mean) / abs(clean mean) × 100`. A zero clean reference is undefined and left blank. Collision/off-road change is reported as percentage-point difference `(degraded rate − clean rate) × 100`.

| Algorithm | Clean completion | Clean collision | Clean off-road | Clean reward | Noise completion | Dropout completion | Combined completion | Combined completion degradation | Mean route progress (clean) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DQN | 0.000 ± 0.000 | 0.222 ± 0.424 | 0.222 ± 0.424 | -4.601 ± 47.501 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | — | 31.309 ± 17.545 | complete |
| PPO | 0.000 ± 0.000 | 0.074 ± 0.267 | 0.481 ± 0.509 | -146.223 ± 418.124 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | — | 31.791 ± 19.757 | complete |
| SAC | 0.000 ± 0.000 | 0.111 ± 0.320 | 0.037 ± 0.192 | -173.495 ± 516.189 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | — | 18.303 ± 11.548 | complete |
| DDPG | 0.000 ± 0.000 | 0.111 ± 0.320 | 0.000 ± 0.000 | -76.742 ± 131.276 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | — | 16.078 ± 15.736 | complete |

## Interpretation

Use the accompanying CSV and figures to discuss task completion, safety events, route progress, reward, and degradation separately. Do not rank algorithms universally on one metric alone.
