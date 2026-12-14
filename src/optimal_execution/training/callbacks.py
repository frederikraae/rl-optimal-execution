import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from optimal_execution.envs import make_env
from optimal_execution.utils.runs import SEED_TRAIN_EVAL


class RewardCallback(BaseCallback):
    def __init__(self, env_cfg, log_path, eval_freq, n=50, seed=SEED_TRAIN_EVAL, verbose = 0):
        super().__init__(verbose)
        self.env, self.path, self.freq, self.n, self.seed = make_env(**env_cfg), log_path, eval_freq, n, seed
        self.steps, self.res = [], []

    def _on_step(self):
        if self.n_calls % self.freq == 0:
            tot = np.zeros((self.n, 3))
            for i in range(self.n):
                obs, _ = self.env.reset(seed=self.seed+i)
                done = False
                while not done:
                    obs, _, term, trunc, info = self.env.step(self.model.predict(obs, deterministic=True)[0])
                    tot[i] += info["reward_ac"], info["reward_is"], info["IS"]
                    done = term or trunc
            self.steps.append(self.num_timesteps)
            self.res.append(tot)
            np.savez(self.path, timesteps=self.steps, results=self.res)
        return True
