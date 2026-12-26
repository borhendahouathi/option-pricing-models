"""Fit risk-neutral Heston parameters to a European option snapshot."""

from collections.abc import Mapping
from math import exp, isfinite, log
from numbers import Integral, Real

import numpy as np
from scipy.optimize import least_squares

from .greeks import black_scholes_greeks
from .heston import heston_price
from .implied_volatility import implied_volatility
from .pricing import _validate_option_type


_PARAMETERS = ("v0", "kappa", "theta", "xi", "rho")


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _snapshot(quotes, S0, r, q):
    contracts, prices = [], []
    seen = set()
    for row in quotes:
        if not isinstance(row, Mapping) or not {"K", "tau", "option_type", "market_price"} <= row.keys():
            raise ValueError("Each quote requires K, tau, option_type and market_price")
        for name, value in (("S0", S0), ("r", r), ("q", q)):
            if name in row and _finite(name, row[name]) != value:
                raise ValueError(f"Inconsistent snapshot {name}")
        strike = _finite("K", row["K"])
        tau = _finite("tau", row["tau"])
        price = _finite("market_price", row["market_price"])
        kind = _validate_option_type(row["option_type"])
        if strike <= 0 or tau <= 0:
            raise ValueError("K and tau must be positive")
        if (strike, tau) in seen:
            raise ValueError("Use only one quote per strike and expiry, including parity pairs")
        seen.add((strike, tau))
        prepaid = S0 * exp(-q * tau)
        discounted = strike * exp(-r * tau)
        upper, other = (prepaid, discounted) if kind == "call" else (discounted, prepaid)
        if not max(upper - other, 0.) <= price <= upper:
            raise ValueError("market_price violates European option bounds")
        contracts.append(dict(K=strike, tau=tau, option_type=kind))
        prices.append(price)
    if len(contracts) < len(_PARAMETERS):
        raise ValueError("Supply at least five distinct quotes for five Heston parameters")
    return contracts, np.array(prices)


def heston_calibration(quotes, *, S0, r, initial_params=None, weighting="price", q=0., max_nfev=100):
    """Fit five parameters with bounded least squares and constant rates.

    Supply mappings with K, tau, option_type and market_price, preferably
    on both sides of the forward at several maturities. Use a single quote
    per strike and expiry. initial_params maps v0, kappa, theta, xi, rho.
    By default the nearest forward strike at the shortest invertible expiry
    supplies the variance seed (fallback 0.04).

    Inverse-vega weighting divides by the observed Black-Scholes vega,
    floored at 0.001 * S0. Noninvertible quotes use the same floor.
    objective is the sum of squared weighted errors. residuals are model
    minus market prices in original order and price units. Check success
    and reprice from several starts before interpreting fitted parameters.
    """
    S0, r, q = _finite("S0", S0), _finite("r", r), _finite("q", q)
    if S0 <= 0:
        raise ValueError("S0 must be positive")
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, Integral) or max_nfev <= 0:
        raise ValueError("max_nfev must be a positive integer")
    if weighting not in ("price", "inverse_vega"):
        raise ValueError("weighting must be 'price' or 'inverse_vega'")
    contracts, observed = _snapshot(quotes, S0, r, q)
    scales = np.ones_like(observed)
    if initial_params is None or weighting == "inverse_vega":
        seeds = []
        for i, contract in enumerate(contracts):
            tau = contract["tau"]
            prepaid = S0 * exp(-q * tau)
            try:
                sigma = implied_volatility(observed[i], r=r, S0=prepaid, **contract)
            except ValueError:
                if weighting == "inverse_vega":
                    scales[i] = .001 * S0
                continue
            distance = abs(log(contract["K"] / S0) - (r - q) * tau)
            seeds.append((tau, distance, sigma**2))
            if weighting == "inverse_vega":
                vega = black_scholes_greeks(sigma, r=r, S0=prepaid, **contract)["vega"]
                scales[i] = max(.001 * S0, vega)
        if initial_params is None:
            variance = min(seeds)[2] if seeds else .04
            initial_params = dict(v0=variance, kappa=2., theta=variance, xi=.3, rho=-.5)

    if not isinstance(initial_params, Mapping) or set(initial_params) != set(_PARAMETERS):
        raise ValueError("initial_params must contain v0, kappa, theta, xi and rho")
    start = [_finite(name, initial_params[name]) for name in _PARAMETERS]

    def prices(values):
        parameters = tuple(map(float, values))
        return np.array([
            heston_price(*parameters, r=r, S0=S0, q=q, **contract)
            for contract in contracts
        ])

    result = least_squares(
        lambda values: (prices(values) - observed) / scales,
        start,
        bounds=([0., 0., 0., 0., -1.], [np.inf, np.inf, np.inf, np.inf, 1.]),
        x_scale="jac",
        max_nfev=max_nfev,
    )
    params = dict(zip(_PARAMETERS, map(float, result.x)))
    fitted = prices(result.x)
    return {
        "params": params,
        "success": result.success,
        "message": result.message,
        "nfev": result.nfev,
        "objective": float(2 * result.cost),
        "model_prices": fitted,
        "residuals": fitted - observed,
        "feller_satisfied": 2 * params["kappa"] * params["theta"] >= params["xi"]**2,
    }
