import numpy as np
import gymnasium as gym
from gymnasium import spaces

class TradingModelEnv(gym.Env):

    def __init__(
            self,
            S0=10.0,        # initial stock price
            X=20,           # initial holdings
            T=10,           # liquidation time
            N=10,           # number of time periods
            sigma=0.01,     # volatility
            gamma=0.001,    # permanet impact coefficient
            eta=0.002,      # temporary impact coefficient
            lam=0,          # risk-aversion parameter
            
            render_mode=None,
            state_type="XT",
            reward_type="ac",
            impact="deterministic",
            history_length=3,
            noise_level=0,
            
            # Stochastic impact parameters (default based on Macri & Lillo)
            lambda_gamma=1,
            theta_gamma=None, #1e-3,
            sigma_gamma=2e-3,  #2e-3,

            lambda_eta=1,
            theta_eta=None, #2e-3, 
            sigma_eta=2e-3,   #2e-3,

            rho=0.9,
    ):
        super().__init__()

        self.S0 = S0
        self.X = X
        self.T = T
        self.N = N
        self.tau = T / N
        self.sigma = sigma
        self.gamma = gamma
        self.eta = eta
        self.lam = lam

        self.render_mode = render_mode
        self.noise_level = noise_level

        # Handle state type
        if state_type not in ("XT", "XTS", "XTSdS", "XTS-history", "XTS-noisy", "oracle"):
             raise ValueError("state_type must be 'XT', 'XTS', 'XTSdS', 'XTS-history', 'XTS-noisy' or 'oracle'.")

        self.state_type = state_type

        # Handle histpry length
        if state_type == "XTS-history" and history_length < 1:
            raise ValueError("history_length must be at least 1.")

        self.history_length = history_length

        # Handle reward type
        if reward_type not in ("ac", "is"):
            raise ValueError("reward_type must be 'ac' or 'is'.")

        self.reward_type = reward_type

        if self.state_type == "XT":
            obs_low = np.array([0, 0], dtype=np.float32)
            obs_high = np.array([self.X, 1], dtype=np.float32)
        elif self.state_type == "XTS":
            obs_low = np.array([0, 0, -np.inf], dtype=np.float32)
            obs_high = np.array([self.X, 1, np.inf], dtype=np.float32)
        elif self.state_type == "XTSdS":
            obs_low = np.array([0, 0, -np.inf, -np.inf], dtype=np.float32)
            obs_high = np.array([self.X, 1, np.inf, np.inf], dtype=np.float32)
        elif self.state_type == "XTS-history":
            obs_low = np.concatenate((
                np.array([0, 0,], dtype=np.float32),
                np.full(history_length + 1, -np.inf, dtype=np.float32)
            ))
            obs_high = np.concatenate((
                np.array([self.X, 1], dtype=np.float32),
                np.full(history_length + 1, np.inf, dtype=np.float32)
            ))
        elif self.state_type == "XTS-noisy":
            obs_low = np.array([0, 0, -np.inf, -np.inf, -np.inf], dtype=np.float32)
            obs_high = np.array([self.X, 1, np.inf, np.inf, np.inf], dtype=np.float32)
        elif self.state_type == "oracle":
            obs_low = np.array([0, 0, -np.inf, -np.inf, -np.inf], dtype=np.float32)
            obs_high = np.array([self.X, 1, np.inf, np.inf, np.inf], dtype=np.float32)
        
        # Handle impact mode
        if impact not in ("deterministic", "stochastic"):
            raise ValueError(f"Unknown impact mode: {impact}")
        
        self.impact = impact

        self.lambda_gamma = lambda_gamma
        self.theta_gamma = gamma if theta_gamma is None else theta_gamma
        self.sigma_gamma = sigma_gamma
        
        self.lambda_eta = lambda_eta
        self.theta_eta = eta if theta_eta is None else theta_eta
        self.sigma_eta = sigma_eta
        
        self.rho = rho

        # Validate correlation and check Feller condition
        if not -1.0 <= rho <= 1.0:
             raise ValueError("rho must be between -1 and 1.")

        if 2 * self.lambda_gamma * self.theta_gamma <= self.sigma_gamma ** 2:
             raise ValueError("Feller condition violated for gamma.")
        
        if 2 * self.lambda_eta * self.theta_eta <= self.sigma_eta ** 2:
             raise ValueError("Feller condition violated for eta.")


        # Current impact state (initialized in reset, if needed)
        self.gamma_k = None
        self.eta_k = None

        # Observation space
        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32
        )

        # Action space
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        self.x = None
        self.S = None
        self.k = None
        self.IS = None
        self.delta_S = None
        self.reward_ac = None
        self.reward_is = None
        self.price_history = None
        self.gamma_k_noisy = None
        self.eta_k_noisy = None


    # HELPER FUNCTIONS

    def _permanent_impact(self, v):
        """g(v): permanent impact as a function of trading rate v."""
        return self.gamma_k * v
    

    def _temporary_impact(self, v):
        """h(v): temporary impact as a function of trading rate v."""
        return self.eta_k * v
        

    def _update_stochastic_impact(self):
        max_lam = max(self.lambda_gamma, self.lambda_eta)

        # keep max_lam * dt <= 0.5
        n_substeps = max(1, int(np.ceil(2 * max_lam * self.tau)))
        dt = self.tau / n_substeps

        for _ in range(n_substeps):
            xi_1 = self.np_random.normal(0,1)
            xi_rho = self.np_random.normal(0,1)
            xi_2 = self.rho * xi_1 + np.sqrt(1 - self.rho**2) * xi_rho

            gamma_prev = self.gamma_k
            eta_prev = self.eta_k

            self.gamma_k = (
                gamma_prev 
                + self.lambda_gamma 
                * (self.theta_gamma - gamma_prev) * dt 
                + self.sigma_gamma 
                * np.sqrt(max(gamma_prev, 0.0)) 
                * np.sqrt(dt) * xi_1
            )

            self.eta_k = (
                eta_prev
                + self.lambda_eta
                * (self.theta_eta - eta_prev) * dt
                + self.sigma_eta
                * np.sqrt(max(eta_prev, 0.0))
                * np.sqrt(dt) * xi_2
            )

            # Full truncation safeguard (TODO find a better way)
            self.gamma_k = max(self.gamma_k, 0.0)
            self.eta_k = max(self.eta_k, 0.0)

    def _update_noisy_impact(self, noise_level):
        # self.gamma_k_noisy = self.gamma_k + level * self.theta_gamma * self.np_random.normal(0, 1)
        # self.eta_k_noisy = self.eta_k + level * self.theta_eta * self.np_random.normal(0, 1)
        self.gamma_k_noisy = (1 - noise_level) * self.gamma_k + noise_level * self.theta_gamma * self.np_random.normal(0, 1)
        self.eta_k_noisy = (1 - noise_level) * self.eta_k + noise_level * self.theta_eta * self.np_random.normal(0, 1)



    def _get_obs(self):
        t_left = (self.T - self.k * self.tau) / self.T
        if self.state_type == "XT":
            return np.array([self.x, t_left], dtype=np.float32)
        elif self.state_type == "XTS":
            return np.array([self.x, t_left, self.S], dtype=np.float32)
        elif self.state_type == "XTSdS":
            return np.array([self.x, t_left, self.S, self.delta_S], dtype=np.float32)
        elif self.state_type == "XTS-history":
            return np.array([self.x, t_left, *self.price_history[-(self.history_length + 1):]], dtype=np.float32)
        elif self.state_type == "XTS-noisy":
            return np.array([self.x, t_left, self.S, self.gamma_k_noisy, self.eta_k_noisy], dtype=np.float32)
        elif self.state_type == "oracle":
            return np.array([self.x, t_left, self.S, self.gamma_k, self.eta_k], dtype=np.float32)


    def _get_info(self):
        return {"k": self.k, "x": self.x, "S": self.S, "gamma_k": self.gamma_k, "eta_k": self.eta_k, "gamma_k_noisy": self.gamma_k_noisy, "eta_k_noisy": self.eta_k_noisy, "IS": self.IS, "reward_ac": self.reward_ac, "reward_is": self.reward_is}


    # STEP FUNCTION

    def step(self, action):
        if self.k == self.N - 1: # terminal case
            n_k = self.x
        else:
            # calculate n_k from action
            a_k = action[0]
            n_k = a_k * self.x

        # update inventory and implementation shortfall (IS)
        self.x -= n_k
        v_k = n_k / self.tau

        S_tilde = self.S - self._temporary_impact(v_k)
        
        self.IS = float((self.X * self.S0) / self.N - S_tilde * n_k)

        # compute IS reward
        self.reward_is = -float(
            (self.X * self.S0) / self.N - 
            (self.S - self._temporary_impact(v_k)) * n_k 
            + self.lam * self.sigma ** 2 * self.tau * self.x ** 2)

        # compute AC reward
        self.reward_ac = float(
             -self.tau * (
                  self._permanent_impact(v_k) * self.x 
                  + self.lam * self.sigma ** 2 * self.x ** 2
                ) 
                - n_k * self._temporary_impact(v_k))

        if self.reward_type == "ac":
            reward = self.reward_ac
        elif self.reward_type == "is":
            reward = self.reward_is


        # update reference price
        if self.k < self.N - 1:
            S_prev = self.S
            xi_k = self.np_random.normal(0, 1) # draw xi from gaussian with mean 0 and unit variance
            self.S += self.sigma * self.tau ** (1/2) * xi_k - self.tau * self._permanent_impact(v_k)

            self.delta_S = self.S - S_prev
            self.price_history.append(self.S)

        # Update impact coefficients in the stochastic case
        if self.impact == "stochastic" and self.k < self.N - 1:
             self._update_stochastic_impact()

        # Update noisy impact coefficients in the stochastic case
        if self.impact == "stochastic" and self.k < self.N - 1:
            self._update_noisy_impact(noise_level=self.noise_level)

        # increment time step
        self.k += 1

        terminated = (self.k == self.N)
        truncated = False

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info


    # RESET FUNCTION

    def reset(self, seed=None, options=None):
            super().reset(seed=seed)
    
            self.x = self.X
            self.S = self.S0
            self.k = 0
            self.IS = 0.0
            self.delta_S = 0.0
            self.reward_ac = 0.0
            self.reward_is = 0.0
            self.price_history = [self.S0] * (self.history_length + 1)

            if self.impact == "deterministic":
                 self.gamma_k = self.gamma
                 self.eta_k = self.eta

                 self.gamma_k_noisy = self.gamma
                 self.eta_k_noisy = self.eta
            else:
                 self.gamma_k = self.theta_gamma
                 self.eta_k = self.theta_eta

                 self.gamma_k_noisy = self.theta_gamma
                 self.eta_k_noisy = self.theta_eta
    
            observation = self._get_obs()
            info = self._get_info()
            return observation, info


    # RENDER FUNCTION

    def render(self):
        if self.render_mode == "human":
            print(f"k={self.k:3d}  x_k={self.x:8.2f}  S_k={self.S:8.4f}")


    # CLOSE FUNCTION

    def close(self):
        pass
        