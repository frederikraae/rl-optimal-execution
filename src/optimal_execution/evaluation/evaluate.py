import numpy as np
from stable_baselines3 import PPO

from optimal_execution.envs import TradingModelEnv, make_env
from optimal_execution.evaluation.policies import make_policy

KEYS = ["x", "S", "gamma_k", "eta_k", "gamma_k_noisy", "eta_k_noisy", "IS"]


def rollout(env, act, n_episodes, seed):
    u = env.unwrapped
    N = u.N
    rewards = np.zeros((n_episodes, N))
    traj = {k: np.zeros((n_episodes, N)) for k in KEYS}
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed+i)
        for k in range(N):
            obs, r, *_, info = env.step(act(obs))
            rewards[i, k] = r
            for key in KEYS:
                traj[key][i, k] = info[key]
    return {"total_reward": rewards.sum(axis=1), "rewards": rewards, "X": u.X, "T": u.T, **traj}


def evaluate_ppo(model_path, env_cfg, n_episodes, seed):
    env = make_env(**env_cfg)
    model = PPO.load(model_path)
    act = lambda obs: model.predict(obs, deterministic=True)[0]
    return rollout(env, act, n_episodes, seed)


def evaluate_policy(name, env_cfg, n_episodes, seed):
    env = TradingModelEnv(**env_cfg)
    return rollout(env, make_policy(name, env).act, n_episodes, seed)