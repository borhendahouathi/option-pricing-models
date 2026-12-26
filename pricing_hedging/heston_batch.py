"""Batched dividend-free European call values and Heston sensitivities."""

from math import exp
from numbers import Real

import numpy as np
from scipy.special import roots_legendre

from .greeks import heston_greeks
from .heston import _log_forward_cf, heston_price


def _fourier_rule(tau, kappa, theta, xi, rho, refined):
    order = 88 if refined else 64
    cutoff = 128 + 64 * np.ceil((4 if refined else 3) / tau)
    edges = np.r_[0., 2., 8., 32., np.arange(96., cutoff + 64, 64.)]
    nodes, weights = roots_legendre(order)
    half = np.diff(edges)[:, None] / 2
    u = (edges[:-1, None] + half * (1 + nodes)).ravel()
    weight = (half * weights).ravel() / (np.pi * (u*u + .25))

    def log_cf(variance):
        return np.array([
            _log_forward_cf(complex(t, -.5), t*t + .25, variance, kappa, theta, xi, rho, tau)
            for t in u
        ])

    # Log characteristic function is affine in current variance.
    intercept = log_cf(0.)
    return u, weight, intercept, log_cf(1.) - intercept


def heston_call_batch(*, S0, v0, kappa, theta, xi, rho, r, tau, K,
                      refined=False, delta_only=False):
    """Return delta, price and variance_sensitivity arrays for one expiry.

    S0 is a nonempty vector. v0 is scalar or one variance per spot.
    delta_only omits both price and variance_sensitivity. The refined rule
    increases the order and cutoff for convergence comparisons. Fixed panels
    were benchmarked on monthly dates. Use scalar integration for short
    maturities, extreme moneyness, or insufficient Fourier tail decay.
    """
    for value in (kappa, theta, xi, rho, r, tau, K):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("Model and contract parameters must be finite real numbers")
    if min(kappa, theta, xi) < 0 or abs(rho) > 1 or min(tau, K) <= 0:
        raise ValueError("Invalid Heston parameters, strike or time to expiry")
    spots = np.asarray(S0, dtype=float)
    if spots.ndim != 1 or not spots.size or not np.all(np.isfinite(spots) & (spots > 0)):
        raise ValueError("Supply a nonempty vector of positive finite spots")
    variance = np.broadcast_to(np.asarray(v0, dtype=float), spots.shape)
    if not np.all(np.isfinite(variance) & (variance >= 0)):
        raise ValueError("Variance must be finite and nonnegative")

    bond = K * exp(-r * tau)
    if not np.isfinite(bond) or bond <= 0:
        raise ValueError("Invalid discounted strike")
    log_forward = np.log(spots / bond)
    fields = ("delta",) if delta_only else ("delta", "price", "variance_sensitivity")
    result = {key: np.empty_like(spots) for key in fields}
    fast = np.zeros(spots.size, dtype=bool)
    if tau >= 1/12 and xi > 0 and kappa * theta > 0 and abs(rho) < 1:
        u, weight, intercept, slope = _fourier_rule(tau, kappa, theta, xi, rho, refined)
        # Reject unresolved tails and rapid oscillations on the widest panels.
        tail = intercept[-1].real + slope[-1].real * variance
        fast = (tail < -30) & (abs(log_forward) <= 1.) & (variance <= 1.)
        indices = np.flatnonzero(fast)
        for start in range(0, len(indices), 256):
            block = indices[start:start + 256]
            spot = spots[block]
            phase = log_forward[block, None] * (1j * u)
            integrand = weight * np.exp(phase + intercept + variance[block, None] * slope)
            delta_integral = (integrand * (.5 + 1j*u)).real.sum(axis=1)
            result["delta"][block] = 1 - np.sqrt(bond / spot) * delta_integral
            if not delta_only:
                scale = np.sqrt(spot * bond)
                price = spot - scale * integrand.real.sum(axis=1)
                result["price"][block] = np.clip(price, np.maximum(spot - bond, 0), spot)
                result["variance_sensitivity"][block] = -scale * (integrand * slope).real.sum(axis=1)
                invalid = (price < np.maximum(spot - bond, 0) - 5e-10 * scale) | (price > spot)
                fast[block[invalid]] = False

    for i in np.flatnonzero(~fast):
        terms = dict(S0=spots[i], v0=variance[i], kappa=kappa, theta=theta,
                     xi=xi, rho=rho, r=r, tau=tau, K=K, option_type="call")
        greeks = heston_greeks(**terms)
        result["delta"][i] = greeks["delta"]
        if not delta_only:
            result["price"][i] = heston_price(**terms)
            result["variance_sensitivity"][i] = greeks["variance_sensitivity"]
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ArithmeticError("Non-finite Heston value")
    return result
