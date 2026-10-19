import numpy as np
from stable_baselines3 import DDPG, DQN, PPO, SAC

from autonomous_rl.agents.registry import build_model
from autonomous_rl.environment.driving_env import make_env
from autonomous_rl.environment.sensor_degradation import apply_sensor_degradation


def test_sensor_degradation_keeps_ranges_valid():
    values = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    degraded = apply_sensor_degradation(values, gaussian=0.25, dropout=0.2, sector=0.1, rng=np.random.default_rng(0))
    assert degraded.shape == values.shape
    assert degraded.min() >= 0.0
    assert degraded.max() <= 1.0


def test_degradation_levels_have_expected_order():
    values = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    rng = np.random.default_rng(0)
    zero = apply_sensor_degradation(values, gaussian=0.0, dropout=0.0, sector=0.0, rng=rng)
    low = apply_sensor_degradation(values, gaussian=0.1, dropout=0.1, sector=0.0, rng=np.random.default_rng(1))
    med = apply_sensor_degradation(values, gaussian=0.25, dropout=0.25, sector=0.0, rng=np.random.default_rng(2))
    high = apply_sensor_degradation(values, gaussian=0.5, dropout=0.5, sector=0.0, rng=np.random.default_rng(3))
    assert np.allclose(zero, values)
    assert np.mean(np.abs(low - values)) < np.mean(np.abs(med - values)) < np.mean(np.abs(high - values))


def test_synthetic_model_smoke_training():
    env = make_env(algorithm="dqn", seed=1)
    model = build_model("dqn", env, seed=1)
    model.learn(total_timesteps=200)
    env.close()

    env_ppo = make_env(algorithm="ppo", seed=2)
    model_ppo = build_model("ppo", env_ppo, seed=2)
    model_ppo.learn(total_timesteps=200)
    env_ppo.close()


def test_all_four_algorithms_save_and_reload(tmp_path):
    for algorithm in ["dqn", "ppo", "sac", "ddpg"]:
        env = make_env(algorithm=algorithm, seed=7)
        model = build_model(algorithm, env, seed=7)
        model.learn(total_timesteps=80)
        folder = tmp_path / "audit"
        folder.mkdir(exist_ok=True)
        path = folder / f"{algorithm}_audit_model"
        model.save(path)
        if algorithm == "dqn":
            loader = DQN.load
        elif algorithm == "ppo":
            loader = PPO.load
        elif algorithm == "sac":
            loader = SAC.load
        else:
            loader = DDPG.load
        reloaded = loader(path)
        obs, _ = env.reset(seed=9)
        action, _ = reloaded.predict(obs, deterministic=True)
        assert action is not None
        env.close()
