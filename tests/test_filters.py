import itertools

import numpy as np
import pytest

from particle import BootstrapFilter, EKF
from particle.filters import (multinomial_resample, residual_resample,
                              systematic_resample)


def test_systematic_resample_covers_counts():
    rng = np.random.default_rng(0)
    w = np.array([0.5, 0.3, 0.2])
    idx = systematic_resample(w, rng)
    assert len(idx) == 3
    assert idx.min() >= 0 and idx.max() <= 2
    assert set(idx).issubset({0, 1, 2})


def test_residual_resample_keeps_integer_parts():
    rng = np.random.default_rng(1)
    w = np.array([0.4, 0.25, 0.2, 0.15])
    idx = residual_resample(w, rng)
    counts = np.bincount(idx, minlength=4)
    # the floor of each weight is kept exactly, the rest is topped up at random
    assert counts[0] >= 1 and counts[1] >= 1
    assert counts.sum() == 4


def test_resampled_indices_are_valid():
    rng = np.random.default_rng(2)
    w = np.array([0.7, 0.3])
    for resample in (systematic_resample, residual_resample, multinomial_resample):
        idx = resample(w, rng)
        assert idx.min() >= 0 and idx.max() < 2


def test_pf_tracks_the_kitagawa_model_and_reports_ess():
    # the classic one-dimensional nonlinear model: x_t = 0.5 x + 25x/(1+x^2)
    # + 8 cos(1.2 t) + noise, observed through y = x^2 / 20 + noise
    T = 100
    rng = np.random.default_rng(3)
    x_true = np.empty(T + 1)
    x_true[0] = 1.0
    for t in range(1, T + 1):
        x_true[t] = (0.5 * x_true[t - 1] + 25 * x_true[t - 1] / (1 + x_true[t - 1] ** 2)
                     + 8 * np.cos(1.2 * t) + rng.normal(0, 1.0))
    y = x_true[1:] ** 2 / 20 + rng.normal(0, 1.0, T)

    steps = itertools.count(1)

    def dynamics(x, r):
        t = next(steps)
        return 0.5 * x + 25 * x / (1 + x ** 2) + 8 * np.cos(1.2 * t) + r.normal(0, 1, len(x))

    pf = BootstrapFilter(10000, rng=np.random.default_rng(3))
    est, ess = pf.run_with_state(
        y, dynamics,
        lambda x, yy: -0.5 * (yy - x ** 2 / 20) ** 2 - 0.5 * np.log(2 * np.pi),
        lambda n: rng.normal(1.0, 3.0, n),
    )
    assert np.all(np.isfinite(est))
    assert np.all(ess >= 1.0)
    # the Kitagawa model is bimodal, so a bootstrap filter occasionally loses
    # the mode for a step; 1.5 leaves room for one such miss over 100 steps
    assert np.mean(np.abs(est - x_true[1:])) < 1.5


def test_pf_matches_the_exact_kf_on_a_linear_model():
    # x_t = 0.9 x + N(0, 0.3), y = x + N(0, 0.5); the exact posterior mean
    # comes from a plain Kalman filter written out here
    T = 80
    rng = np.random.default_rng(4)
    x = np.empty(T + 1)
    x[0] = 0.0
    for t in range(1, T + 1):
        x[t] = 0.9 * x[t - 1] + rng.normal(0, np.sqrt(0.3))
    y = x[1:] + rng.normal(0, np.sqrt(0.5), T)

    m, p = 0.0, 1.0
    kf_mean = np.empty(T)
    for t in range(T):
        m_pred, p_pred = 0.9 * m, 0.81 * p + 0.3
        k = p_pred / (p_pred + 0.5)
        m = m_pred + k * (y[t] - m_pred)
        p = (1 - k) * p_pred
        kf_mean[t] = m

    pf = BootstrapFilter(20000, rng=np.random.default_rng(4))
    est = pf.run(
        y,
        lambda x, r: 0.9 * x + r.normal(0, np.sqrt(0.3), len(x)),
        lambda x, yy: -0.5 * (yy - x) ** 2 / 0.5 - 0.5 * np.log(2 * np.pi * 0.5),
        lambda n: rng.normal(0.0, 1.0, n),
    )
    assert np.mean(np.abs(est - kf_mean)) < 0.08


def test_ekf_matches_the_exact_kf_when_the_model_is_linear():
    T = 60
    rng = np.random.default_rng(5)
    x = np.empty(T + 1)
    x[0] = 0.0
    for t in range(1, T + 1):
        x[t] = 0.9 * x[t - 1] + rng.normal(0, np.sqrt(0.3))
    y = x[1:] + rng.normal(0, np.sqrt(0.5), T)

    m, p = 0.0, 1.0
    kf_mean = np.empty(T)
    for t in range(T):
        m_pred, p_pred = 0.9 * m, 0.81 * p + 0.3
        k = p_pred / (p_pred + 0.5)
        m = m_pred + k * (y[t] - m_pred)
        p = (1 - k) * p_pred
        kf_mean[t] = m

    ekf = EKF(q=0.3, r=0.5)
    est = ekf.run(y, lambda x, t: 0.9 * x, lambda x: 0.9,
                  lambda x: x, lambda x: 1.0, 0.0, 1.0)
    assert np.allclose(est, kf_mean)


def test_pf_beats_the_ekf_on_the_nonlinear_model():
    T = 100
    rng = np.random.default_rng(6)
    errs_pf, errs_ekf = [], []
    for s in range(5):
        r = np.random.default_rng(100 + s)
        x_true = np.empty(T + 1)
        x_true[0] = 1.0
        for t in range(1, T + 1):
            x_true[t] = (0.5 * x_true[t - 1] + 25 * x_true[t - 1] / (1 + x_true[t - 1] ** 2)
                         + 8 * np.cos(1.2 * t) + r.normal(0, 1.0))
        y = x_true[1:] ** 2 / 20 + r.normal(0, 1.0, T)

        steps = itertools.count(1)
        pf = BootstrapFilter(2000, rng=np.random.default_rng(100 + s))
        est_pf = pf.run(
            y,
            lambda x, rr: 0.5 * x + 25 * x / (1 + x ** 2) + 8 * np.cos(1.2 * next(steps)) + rr.normal(0, 1, len(x)),
            lambda x, yy: -0.5 * (yy - x ** 2 / 20) ** 2 - 0.5 * np.log(2 * np.pi),
            lambda n: r.normal(1.0, 3.0, n),
        )
        ekf = EKF(q=1.0, r=1.0)
        est_ekf = ekf.run(
            y,
            lambda x, t: 0.5 * x + 25 * x / (1 + x ** 2) + 8 * np.cos(1.2 * (t + 1)),
            lambda x: 0.5 + 25 * (1 - x ** 2) / (1 + x ** 2) ** 2,
            lambda x: x ** 2 / 20,
            lambda x: x / 10,
            1.0, 4.0,
        )
        errs_pf.append(np.mean(np.abs(est_pf - x_true[1:])))
        errs_ekf.append(np.mean(np.abs(est_ekf - x_true[1:])))
    assert np.mean(errs_pf) < np.mean(errs_ekf)
