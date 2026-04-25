"""
C5: Custom Bayesian Optimization from scratch using GP posterior
and Expected Improvement acquisition function.

No external optimization libraries (Optuna, DEAP, pymoo) are used.
GP backend is sklearn's GaussianProcessRegressor.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


# ---------------------------------------------------------------------------
# C5: Expected Improvement acquisition function
# ---------------------------------------------------------------------------

def expected_improvement(X_candidate, gp, y_best, xi=0.01):
    """
    C5: Standard Expected Improvement.
    EI = E[max(f(x) - f_best - xi, 0)]
    Uses GP posterior mean and std. Handles std=0 gracefully.

    Parameters
    ----------
    X_candidate : np.ndarray, shape (n, d) or (d,)
    gp : fitted GaussianProcessRegressor
    y_best : float — best observed value so far
    xi : float — exploration-exploitation tradeoff

    Returns
    -------
    np.ndarray — EI values, shape (n,)
    """
    X_candidate = np.atleast_2d(X_candidate)
    mu, sigma = gp.predict(X_candidate, return_std=True)
    sigma = np.maximum(sigma, 1e-8)

    improvement = mu - y_best - xi
    Z = improvement / sigma
    ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma < 1e-7] = 0.0
    return ei


# ---------------------------------------------------------------------------
# C5: Acquisition function optimization via L-BFGS-B
# ---------------------------------------------------------------------------

def optimize_acquisition(bounds, gp, y_best, n_restarts=10, rng=None):
    """
    C5: Maximize EI using scipy.optimize.minimize with L-BFGS-B.
    Uses n_restarts random starting points; returns the argmax EI config.
    """
    if rng is None:
        rng = np.random.RandomState()

    dim = bounds.shape[0]
    best_x = None
    best_ei = -np.inf
    scipy_bounds = list(zip(bounds[:, 0], bounds[:, 1]))

    for _ in range(n_restarts):
        x0 = rng.uniform(bounds[:, 0], bounds[:, 1])

        def neg_ei(x):
            return -expected_improvement(x.reshape(1, -1), gp, y_best)[0]

        try:
            result = minimize(neg_ei, x0, bounds=scipy_bounds, method="L-BFGS-B")
            if -result.fun > best_ei:
                best_ei = -result.fun
                best_x = result.x
        except Exception:
            continue

    # Fallback to random if optimization failed
    if best_x is None:
        best_x = rng.uniform(bounds[:, 0], bounds[:, 1])

    return best_x


# ---------------------------------------------------------------------------
# C5: BayesianOptimizer class
# ---------------------------------------------------------------------------

class BayesianOptimizer:
    """
    C5: Bayesian Optimization with GP surrogate and EI acquisition.
    Supports warm-start from knowledge base (C2).
    """

    def __init__(self, bounds, n_initial=5):
        self.bounds = bounds
        self.n_initial = n_initial
        self.X_observed = []
        self.Y_observed = []
        self.gp = GaussianProcessRegressor(
            kernel=Matern(nu=2.5),
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=3,
        )
        self.rng = np.random.RandomState(42)
        self._fitted = False

    def warm_start(self, X, Y):
        """C2: Initialize optimizer with prior observations from knowledge base."""
        if len(X) > 0:
            self.X_observed = [x.copy() for x in X]
            self.Y_observed = list(Y)
            if len(self.X_observed) >= 2:
                try:
                    self.gp.fit(np.array(self.X_observed), np.array(self.Y_observed))
                    self._fitted = True
                except Exception:
                    self._fitted = False

    def suggest(self):
        """C5: Propose next configuration to evaluate."""
        if len(self.X_observed) < self.n_initial:
            return self.rng.uniform(self.bounds[:, 0], self.bounds[:, 1])

        # Fit GP on all observations and optimize EI
        X = np.array(self.X_observed)
        Y = np.array(self.Y_observed)
        try:
            self.gp.fit(X, Y)
            self._fitted = True
            y_best = np.max(Y)
            return optimize_acquisition(
                self.bounds, self.gp, y_best, n_restarts=10, rng=self.rng
            )
        except Exception:
            return self.rng.uniform(self.bounds[:, 0], self.bounds[:, 1])

    def update(self, x_new, y_new):
        """Update posterior with new observation."""
        self.X_observed.append(x_new.copy())
        self.Y_observed.append(float(y_new))
