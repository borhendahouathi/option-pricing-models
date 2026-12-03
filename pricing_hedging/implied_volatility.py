"""Numerical inversion of dividend-free European Black-Scholes prices."""

from math import exp, isfinite
from numbers import Real

from scipy.optimize import brentq

from .pricing import _validate_option_type, black_scholes_price


def implied_volatility(
    market_price, r, tau, K, S0, option_type,
    *, sigma_min=1e-8, sigma_max=5.0,
) -> float:
    """Recover volatility from the current premium of a European call or put.

    Solve ``black_scholes_price(sigma, ...) - market_price = 0`` using
    Brent's method. Volatility is annualized and expressed as a decimal:
    ``0.20`` means 20%. ``tau`` is the remaining maturity in years.

    The premium must lie strictly between the zero-volatility price and
    the infinite-volatility limit. Expired options and boundary premiums
    are rejected because they do not identify a positive finite volatility.
    The explicit interval [sigma_min, sigma_max] must bracket the root;
    it is never expanded automatically. Roots at either endpoint are valid.
    Invalid inputs and roots outside the bracket raise ValueError.

    Very low Vega makes inversion sensitive to small premium errors.

    Example:
        >>> from pricing_hedging import black_scholes_price, implied_volatility
        >>> price = black_scholes_price(0.20, 0.05, 0.25, 100, 100, "call")
        >>> round(implied_volatility(price, 0.05, 0.25, 100, 100, "call"), 8)
        0.2
    """
    inputs = {
        "market_price": market_price, "r": r, "tau": tau,
        "K": K, "S0": S0, "sigma_min": sigma_min, "sigma_max": sigma_max,
    }
    for name, value in inputs.items():
        if not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{name} must be a finite real scalar")
    for name, value in (("S0", S0), ("K", K), ("tau", tau)):
        if value <= 0:
            raise ValueError(f"{name} must be strictly positive")
    option_type = _validate_option_type(option_type)
    if not 0 < sigma_min < sigma_max:
        raise ValueError("volatility bracket must satisfy 0 < sigma_min < sigma_max")

    try:
        discounted_strike = K * exp(-r * tau)
    except OverflowError as exc:
        raise ValueError("discounted strike must be finite and strictly positive") from exc
    if not isfinite(discounted_strike) or discounted_strike <= 0:
        raise ValueError("discounted strike must be finite and strictly positive")

    if option_type == "call":
        lower_bound = max(S0 - discounted_strike, 0.0)
        upper_bound = S0
    else:
        lower_bound = max(discounted_strike - S0, 0.0)
        upper_bound = discounted_strike
    if not lower_bound < market_price < upper_bound:
        raise ValueError(
            f"market_price must satisfy strict Black-Scholes bounds: "
            f"{lower_bound} < market_price < {upper_bound}"
        )

    def residual(sigma):
        return black_scholes_price(sigma, r, tau, K, S0, option_type) - market_price

    if residual(sigma_min) > 0:
        raise ValueError("implied volatility is below sigma_min; lower the bracket")
    if residual(sigma_max) < 0:
        raise ValueError("implied volatility is above sigma_max; increase the bracket")
    return float(brentq(residual, sigma_min, sigma_max, xtol=1e-12, rtol=1e-12))
