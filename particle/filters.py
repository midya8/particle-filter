"""Bootstrap particle filter and an extended Kalman filter, plain NumPy.

The particle filter is the standard SIR bootstrap filter: propagate
particles through the dynamics, weight them by the observation likelihood,
resample when the effective sample size drops below a threshold. Resampling
schemes: multinomial, systematic, and residual.
"""
import numpy as np


def systematic_resample(weights, rng):
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    return np.searchsorted(np.cumsum(weights), positions)


def residual_resample(weights, rng):
    n = len(weights)
    counts = np.floor(weights * n).astype(int)
    out = np.repeat(np.arange(n), counts)
    extra = rng.multinomial(n - counts.sum(), weights)
    out = np.concatenate([out, np.repeat(np.arange(n), extra)])
    return out


def multinomial_resample(weights, rng):
    return rng.choice(len(weights), size=len(weights), p=weights)


_RESAMPLE = {"systematic": systematic_resample,
             "residual": residual_resample,
             "multinomial": multinomial_resample}


class BootstrapFilter:
    def __init__(self, n_particles, resample_scheme="systematic",
                 resample_threshold=0.5, rng=None):
        self.n_particles = n_particles
        self.scheme = resample_scheme
        self.threshold = resample_threshold
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.ess_history = []

    def run(self, observations, dynamics, observation_ll, x0_sampler):
        """Run over a sequence of observations.

        dynamics(x, rng) propagates the state; observation_ll(x, y) returns
        the log likelihood of one observation given one particle; x0_sampler
        draws the initial particle cloud.
        """
        n = self.n_particles
        x = np.asarray(x0_sampler(n), dtype=float)
        logw = np.zeros(n)
        estimates = np.empty(len(observations))
        self.ess_history = []
        for t, y in enumerate(observations):
            x = dynamics(x, self.rng)
            logw = logw + np.array([observation_ll(xi, y) for xi in x])
            logw -= logw.max()
            w = np.exp(logw)
            w /= w.sum()
            estimates[t] = w @ x
            ess = 1.0 / (w ** 2).sum()
            self.ess_history.append(ess)
            if ess < self.threshold * n:
                idx = _RESAMPLE[self.scheme](w, self.rng)
                x = x[idx]
                logw = np.zeros(n)
        return estimates

    def run_with_state(self, observations, dynamics, observation_ll, x0_sampler):
        """Same run, but also returns the weighted mean at the exact
        post-resample state so tests can check invariants."""
        n = self.n_particles
        x = np.asarray(x0_sampler(n), dtype=float)
        logw = np.zeros(n)
        estimates = np.empty(len(observations))
        all_ess = np.empty(len(observations))
        for t, y in enumerate(observations):
            x = dynamics(x, self.rng)
            logw = logw + np.array([observation_ll(xi, y) for xi in x])
            logw -= logw.max()
            w = np.exp(logw)
            w /= w.sum()
            estimates[t] = w @ x
            ess = 1.0 / (w ** 2).sum()
            all_ess[t] = ess
            if ess < self.threshold * n:
                idx = _RESAMPLE[self.scheme](w, self.rng)
                x = x[idx]
                logw = np.zeros(n)
        self.ess_history = list(all_ess)
        return estimates, all_ess


class EKF:
    """One-dimensional extended Kalman filter."""

    def __init__(self, q, r):
        self.q = q
        self.r = r

    def run(self, observations, f, f_prime, h, h_prime, x0, p0):
        x, p = x0, p0
        estimates = np.empty(len(observations))
        for t, y in enumerate(observations):
            # predict
            x_pred = f(x, t)
            p_pred = f_prime(x) ** 2 * p + self.q
            # update
            h_val = h(x_pred)
            s = h_prime(x_pred) ** 2 * p_pred + self.r
            k = p_pred * h_prime(x_pred) / s
            x = x_pred + k * (y - h_val)
            p = (1 - k * h_prime(x_pred)) * p_pred
            estimates[t] = x
        return estimates
