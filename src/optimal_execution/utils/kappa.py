import numpy as np

def calculate_kappa(T, N, lam, sigma, gamma, eta):
        tau = T / N
        kappa_tilde_sq = (lam * sigma ** 2) / (eta * (1 - gamma * tau / (2 * eta)))
        kappa = (1 / tau) * np.arccosh(1 + (tau ** 2 / 2) * kappa_tilde_sq)

        return kappa