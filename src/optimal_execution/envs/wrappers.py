import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers import RescaleAction
from stable_baselines3.common.monitor import Monitor

from .trading_env import TradingModelEnv

class NormalizeObs(gym.ObservationWrapper):
    """Scale x with X and S with S0."""

    def __init__(self, env):
        super().__init__(env)
        u = env.unwrapped
        if u.state_type == "XT":
            scale = [u.X, 1.0]
        elif u.state_type == "XTS":
            scale = [u.X, 1.0, u.S0]
        elif u.state_type == "XTSdS":
            scale = [u.X, 1.0, u.S0, u.sigma * np.sqrt(u.tau)]  # Normalize with the std from random price motion
        elif u.state_type == "XTS-history":
            scale = [u.X, 1.0] + [u.S0] * (u.history_length + 1)
        elif u.state_type == "XTS-noisy":
            scale = [u.X, 1.0, u.S0, u.theta_gamma, u.theta_eta]  # Normalize with long-run averages for gamma and eta
        elif u.state_type == "oracle":
            scale = [u.X, 1.0, u.S0, u.theta_gamma, u.theta_eta]  # Normalize with long-run averages for gamma and eta
        
        self.scale = np.array(scale, dtype=np.float32)
        self.observation_space = spaces.Box(
            low=env.observation_space.low / self.scale,
            high=env.observation_space.high / self.scale,
            dtype=np.float32
        )

    def observation(self, obs):
        return (obs / self.scale).astype(np.float32)


def make_env(impact="deterministic", state_type="XT", **env_kwargs):
    env = TradingModelEnv(impact=impact, state_type=state_type, **env_kwargs)
    ref = env.X * env.S0
    env = Monitor(env)
    env = NormalizeObs(env)
    env = RescaleAction(env, min_action=np.float32(-1.0), max_action=np.float32(1.0))
    return env
