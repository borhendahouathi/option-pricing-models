"""Functions for simulating full stock-price and variance paths."""

from math import sqrt
from numbers import Real

import numpy as np


def simulate_gbm_paths(S0, drift, sigma, tau, N, n_paths, seed=None):
    """Simulate full geometric Brownian motion paths with the exact formula."""
    _validate_simulation_inputs(S0, drift, sigma, tau, N, n_paths)

    dt = tau / N
    times = np.linspace(0, tau, N + 1)
    paths = np.zeros((n_paths, N + 1))
    paths[:, 0] = S0

    if tau == 0:
        paths[:, 1:] = S0
        return times, paths

    random_generator = np.random.default_rng(seed)
    for i in range(N):
        Z = random_generator.standard_normal(n_paths)
        paths[:, i + 1] = paths[:, i] * np.exp(
            (drift - sigma**2 / 2) * dt + sigma * sqrt(dt) * Z
        )

    return times, paths


def simulate_heston_paths(S0, drift, v0, kappa, theta, xi, rho, tau, N, n_paths, seed=None):
    """Simulate Heston stock and variance paths on a uniform time grid.

    The stock has drift `drift` and instantaneous volatility sqrt(v).
    Variance mean-reverts at speed `kappa` to `theta`, with volatility
    of variance `xi * sqrt(v)` and stock/variance shock correlation `rho`.
    `v0` and `theta` are annualized variances, not volatilities. For
    risk-neutral paths use drift = risk-free rate minus dividend yield.

    Returns (times, stock_paths, variance_paths). The grid has N + 1
    points from 0 to tau (years), and both arrays have shape
    (n_paths, N + 1), including their initial values.

    The scheme is log-Euler for the stock and full-truncation Euler for
    variance. The internal variance state can go negative; its positive
    part is used for drift/diffusion and returned to the caller. This is
    a time-discretization, not exact sampling of the Heston process.
    """
    for name, value in (
        ("S0", S0), ("drift", drift), ("v0", v0), ("kappa", kappa),
        ("theta", theta), ("xi", xi), ("rho", rho), ("tau", tau),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    if S0 <= 0:
        raise ValueError("S0 must be strictly positive")
    for name, value in (("v0", v0), ("kappa", kappa), ("theta", theta), ("xi", xi), ("tau", tau)):
        if value < 0:
            raise ValueError(f"{name} cannot be negative")
    if not -1 <= rho <= 1:
        raise ValueError("rho must be between -1 and 1")
    _validate_path_counts(N, n_paths)

    times = np.linspace(0, tau, N + 1)
    stock_paths = np.empty((n_paths, N + 1))
    variance_paths = np.empty_like(stock_paths)
    stock_paths[:, 0] = S0
    variance_paths[:, 0] = v0
    if tau == 0:
        stock_paths[:, 1:] = S0
        variance_paths[:, 1:] = v0
        return times, stock_paths, variance_paths

    dt = tau / N
    sqrt_dt = sqrt(dt)
    orthogonal_weight = sqrt(1 - rho**2)
    rng = np.random.default_rng(seed)
    raw_variance = variance_paths[:, 0].copy()

    for i in range(N):
        variance = variance_paths[:, i]
        diffusion = np.sqrt(variance) * sqrt_dt
        stock_shock = rng.standard_normal(n_paths)
        stock_paths[:, i + 1] = stock_paths[:, i] * np.exp(
            (drift - variance / 2) * dt + diffusion * stock_shock
        )

        raw_variance += kappa * (theta - variance) * dt
        if xi != 0:
            variance_shock = (
                rho * stock_shock + orthogonal_weight * rng.standard_normal(n_paths)
            )
            raw_variance += xi * diffusion * variance_shock
        variance_paths[:, i + 1] = np.maximum(raw_variance, 0.0)

    return times, stock_paths, variance_paths


def _validate_simulation_inputs(S0, drift, sigma, tau, N, n_paths):
    for name, value in [("S0", S0), ("drift", drift), ("sigma", sigma), ("tau", tau)]:
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if S0 <= 0:
        raise ValueError("S0 must be strictly positive")
    if sigma < 0:
        raise ValueError("sigma cannot be negative")
    if tau < 0:
        raise ValueError("tau cannot be negative")
    _validate_path_counts(N, n_paths)


def _validate_path_counts(N, n_paths):
    for name, value in [("N", N), ("n_paths", n_paths)]:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be at least 1")

