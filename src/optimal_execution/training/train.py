from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv

from optimal_execution.envs import make_env
from optimal_execution.training.callbacks import RewardCallback
from optimal_execution.utils.runs import SEED_TRAIN_EVAL


def build_model(algo_cfg, train_env, seed, tb_dir):
    if algo_cfg["algo"] == "ppo":
        return PPO("MlpPolicy", train_env, seed=seed,
                   tensorboard_log=str(tb_dir), **algo_cfg["params"])
    raise ValueError(f"Unknown algorithm: {algo_cfg['algo']}")


def train(env_cfg, algo_cfg, seed, run_dir, timesteps=None):
    n_envs = algo_cfg["n_envs"]
    N = make_env(**env_cfg).unwrapped.N

    params = dict(algo_cfg["params"])
    params["n_steps"] = algo_cfg["rollout_episodes"] * N
    total = timesteps or algo_cfg["total_episodes"] * N
    
    train_env = DummyVecEnv([lambda: make_env(**env_cfg) for _ in range(n_envs)])
    eval_env = DummyVecEnv([lambda: make_env(**env_cfg)])
    eval_env.seed(SEED_TRAIN_EVAL + seed)

    ev = algo_cfg["eval"]
    eval_freq = max(ev["eval_every_episodes"] * N // n_envs, 1)

    eval_cb = EvalCallback(
        eval_env,
        n_eval_episodes=ev["n_eval_episodes"],
        eval_freq=eval_freq,
        deterministic=True,
        best_model_save_path=str(run_dir / "best"),
        log_path=str(run_dir / "eval")
    )

    reward_cb = RewardCallback(
        env_cfg, 
        log_path=run_dir / "eval" / "rewards.npz", 
        eval_freq=eval_freq
    )

    model = build_model(algo_cfg, train_env, seed, run_dir / "tb")
    model.learn(total_timesteps=total, callback=CallbackList([eval_cb, reward_cb]), progress_bar=True)
    model.save(run_dir / "final_model")