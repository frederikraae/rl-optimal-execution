import numpy as np
from optimal_execution.utils.kappa import calculate_kappa

BENCHMARKS = {"sellall": "Sell all", "twap": "TWAP", "ac": "Almgren-Chriss", "aos": "Approx. Optimal Stochastic"}


def _k_from_obs(obs, N):
    return round((1.0 - float(obs[1])) * N)


class SellAll:
    """Sells everything in the first step."""
    def __init__(self, N):
        self.N = N

    def act(self, obs):
        return np.array([1.0 if _k_from_obs(obs, self.N) == 0 else 0.0], dtype=np.float32)


class TWAP:
    """Sells an equal part in each time step."""
    def __init__(self, N):
        self.N = N

    def act(self, obs):
        k = _k_from_obs(obs, self.N)
        return np.array([1.0 / (self.N - k)], dtype=np.float32)


class FrontierPolicy:
    """The optimal policy when regarding the original Almgren-Chriss model."""
    def __init__(self, X, T, N, sigma, gamma, eta, lam):
        self.X, self.T, self.N = X, T, N
        self.tau = T / N
        self.kappa = calculate_kappa(T, N, lam, sigma, gamma, eta)

    def act(self, obs):
        x_current = obs[0]
        if x_current <= 0:
            return np.array([0.0], dtype=np.float32)    
        j = _k_from_obs(obs, self.N) + 1
        n_j = ((2 * np.sinh(0.5 * self.kappa * self.tau) / np.sinh(self.kappa * self.T))
            * np.cosh(self.kappa * (self.T - (j - 0.5) * self.tau)) * self.X)
        return np.array([np.clip(n_j / x_current, 0.0, 1.0)], dtype=np.float32)


class ApproxOptimalStochastic:
    """An approximate optimal model when the impact functions are stochastic, based on Barger & Lorig (2019)."""
    def __init__(self, env):
        self.env = env
        self.N, self.tau = env.N, env.tau
        self.lambda_gamma, self.theta_gamma = env.lambda_gamma, env.theta_gamma
        self.lambda_eta, self.theta_eta = env.lambda_eta, env.theta_eta

    def act(self, obs):
        x_current = obs[0]
        if x_current <= 0:
            return np.array([0.0], dtype=np.float32)
        k = _k_from_obs(obs, self.N)
        eta_k = max(self.env.eta_k, 1e-5 * self.theta_eta)
        gamma_k = self.env.gamma_k

        n_k = (1 / (self.N - k) 
               + self.tau * self.lambda_eta * (self.theta_eta - eta_k) / (2 * eta_k) 
               + (self.tau ** 2) * (self.N - k) * self.lambda_gamma * (self.theta_gamma - gamma_k) / (6 * eta_k)
                    ) * x_current

        return np.array([np.clip(n_k / x_current, 0.0, 1.0)], dtype=np.float32)


def make_policy(name, env):
    u = env.unwrapped
    if name == "sellall":
        return SellAll(u.N)
    if name == "twap":
        return TWAP(u.N)
    if name == "ac":
        gamma, eta = (u.theta_gamma, u.theta_eta) if u.impact == "stochastic" else (u.gamma, u.eta)
        if u.lam != 0:
            return FrontierPolicy(u.X, u.T, u.N, u.sigma, gamma, eta, u.lam)
        else:
            return TWAP(u.N)
    if name == "aos":
        return ApproxOptimalStochastic(u)
    raise ValueError(name)