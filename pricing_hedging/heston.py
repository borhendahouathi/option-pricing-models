"""European option pricing under risk-neutral Heston dynamics."""

from cmath import exp as complex_exp, sqrt as complex_sqrt
from math import exp, expm1, isfinite, log, pi, sqrt
from numbers import Real
from warnings import catch_warnings, simplefilter

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from .pricing import _validate_option_type, black_scholes_price, payoff


def heston_price(v0, kappa, theta, xi, rho, r, tau, K, S0, option_type, *, q=0.0):
    """Price a European Heston call or put with constant rates and dividends.

    v0 and theta are annualized variances; kappa is the mean-reversion
    speed, xi is vol-of-vol, and rho is the stock/variance shock
    correlation. Supply risk-neutral variance parameters; the stock
    drift is r - q. tau is in years and q is the continuous dividend yield.

    Integrates the terminal log-return characteristic function rather than
    simulating paths. Raises RuntimeError if quadrature fails to converge.
    """
    for name, value in (
        ("v0", v0), ("kappa", kappa), ("theta", theta), ("xi", xi),
        ("rho", rho), ("r", r), ("q", q), ("tau", tau), ("K", K), ("S0", S0),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
    for name, value in (("v0", v0), ("kappa", kappa), ("theta", theta), ("xi", xi), ("tau", tau)):
        if value < 0:
            raise ValueError(f"{name} cannot be negative")
    if min(S0, K) <= 0:
        raise ValueError("S0 and K must be strictly positive")
    if not -1 <= rho <= 1:
        raise ValueError("rho must be between -1 and 1")
    option_type = _validate_option_type(option_type)
    if tau == 0:
        return payoff(K, S0, option_type)

    discounted_spot = S0 * exp(-q * tau)
    discounted_strike = K * exp(-r * tau)
    mean_variance = _average_variance(v0, kappa, theta, tau)
    # This BS price is exact when variance is deterministic; otherwise it
    # is only a numerical control and its Fourier contribution is removed.
    baseline = black_scholes_price(sqrt(mean_variance), r, tau, K, discounted_spot, option_type)
    if xi == 0 or mean_variance == 0:
        return baseline

    log_moneyness = log(S0) - log(K) + (r - q) * tau
    scale = sqrt(discounted_spot) * sqrt(discounted_strike)

    def integrand(u):
        z = complex(u, -0.5)
        z_term = u * u + 0.25  # z*z + i*z on this contour
        bs_log_cf = -0.5 * mean_variance * tau * z_term
        heston_log_cf = _log_forward_cf(z, z_term, v0, kappa, theta, xi, rho, tau)
        return (
            complex_exp(1j * u * log_moneyness)
            * (exp(bs_log_cf) - complex_exp(heston_log_cf))
        ).real / z_term

    try:
        with catch_warnings():
            simplefilter("error", IntegrationWarning)
            correction, _ = quad(integrand, 0, np.inf, epsabs=1e-10, epsrel=1e-9, limit=500)
    except IntegrationWarning as exc:
        raise RuntimeError("Heston price quadrature did not converge") from exc

    # The correction is the same for calls and puts by put-call parity.
    price = baseline + scale * correction / pi
    if option_type == "call":
        lower, upper = max(discounted_spot - discounted_strike, 0.0), discounted_spot
    else:
        lower, upper = max(discounted_strike - discounted_spot, 0.0), discounted_strike
    tolerance = 5e-10 * scale
    if not isfinite(price) or price < lower - tolerance or price > upper + tolerance:
        raise RuntimeError("Heston quadrature produced a price outside the no-arbitrage bounds")
    return min(max(price, lower), upper)


def _average_variance(v0, kappa, theta, tau):
    """Average expected variance, also the exact average if xi is zero."""
    x = kappa * tau
    if x < 1e-5:
        theta_weight = x * (0.5 - x / 6 + x * x / 24)
        return v0 * (1 - theta_weight) + theta * theta_weight
    v0_weight = -expm1(-x) / x
    return v0 * v0_weight + theta * (1 - v0_weight)


def _log_forward_cf(z, z_term, v0, kappa, theta, xi, rho, tau):
    """Log characteristic function of log(S_T / F_0), in the stable branch."""
    b = kappa - rho * xi * 1j * z
    # On the half-shifted contour, write the real part as a sum of
    # nonnegative terms to avoid cancellation near perfect correlation.
    u = z.real
    b_real = b.real
    d = complex_sqrt(
        complex(
            b_real * b_real + xi * xi * (0.25 + (1 - rho * rho) * u * u),
            -2 * b_real * rho * xi * u,
        )
    )
    h = -np.expm1(-d * tau) / (2 * d)
    # (b - d) / xi**2 with the cancellation-free numerator.
    ratio = -z_term / (b + d)
    x = xi * xi * ratio * h
    if abs(x) < 1e-5:
        # Evaluate log(1+x)/x without losing the real part for tiny x.
        log1p_over_x = 1 - x / 2 + x * x / 3 - x**3 / 4
        scaled_log = ratio * h * log1p_over_x
    else:
        scaled_log = np.log1p(x) / (xi * xi)
    c = kappa * theta * (ratio * tau - 2 * scaled_log)
    d_v = -z_term * h / (1 + x)
    return c + d_v * v0
