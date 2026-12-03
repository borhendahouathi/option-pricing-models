"""Black-Scholes inversion, admissibility bounds, and bracket behavior."""

from math import exp

import numpy as np
import pytest

from pricing_hedging import black_scholes_price, implied_volatility


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize(
    "sigma,r,tau,K,S0",
    [
        (0.20, 0.05, 0.25, 100.0, 100.0),
        (0.35, -0.02, 2.0, 120.0, 100.0),
        (0.15, 0.0, 0.5, 90.0, 100.0),
        (0.80, 0.03, 0.1, 110.0, 95.0),
    ],
)
def test_recovers_volatility_and_reprices(option_type, sigma, r, tau, K, S0):
    price = black_scholes_price(sigma, r, tau, K, S0, option_type)
    recovered = implied_volatility(price, r, tau, K, S0, option_type)
    assert isinstance(recovered, float)
    assert recovered == pytest.approx(sigma, abs=1e-10)
    assert black_scholes_price(recovered, r, tau, K, S0, option_type) == pytest.approx(
        price, abs=1e-10
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("r", [-0.05, 0.05])
def test_rejects_price_boundaries_and_outside_prices(option_type, r):
    discounted_strike = 100 * exp(-r)
    lower, upper = (
        (max(100 - discounted_strike, 0), 100)
        if option_type == "call"
        else (max(discounted_strike - 100, 0), discounted_strike)
    )
    for price in (lower - 1, lower, upper, upper + 1):
        with pytest.raises(ValueError, match="strict Black-Scholes bounds"):
            implied_volatility(price, r, 1.0, 100, 100, option_type)


@pytest.mark.parametrize("name", ["market_price", "r", "tau", "K", "S0", "sigma_min", "sigma_max"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, [0.2], 0.2j, "0.2", None])
def test_rejects_nonfinite_or_nonscalar_inputs(name, value):
    inputs = dict(market_price=10, r=0.05, tau=1, K=100, S0=100, option_type="call")
    inputs[name] = value
    with pytest.raises(ValueError, match=name):
        implied_volatility(**inputs)


@pytest.mark.parametrize("name", ["S0", "K", "tau"])
@pytest.mark.parametrize("value", [0, -1])
def test_requires_positive_contract_inputs(name, value):
    inputs = dict(market_price=10, r=0.05, tau=1, K=100, S0=100, option_type="call")
    inputs[name] = value
    with pytest.raises(ValueError, match=f"{name} must be strictly positive"):
        implied_volatility(**inputs)


def test_option_type_validation_and_case_normalization():
    price = black_scholes_price(0.2, 0.05, 1, 100, 100, "call")
    assert implied_volatility(price, 0.05, 1, 100, 100, "CALL") == pytest.approx(0.2)
    with pytest.raises(ValueError, match="option_type"):
        implied_volatility(price, 0.05, 1, 100, 100, "invalid")


@pytest.mark.parametrize("sigma_min,sigma_max", [(0, 5), (-1, 5), (1, 1), (2, 1)])
def test_rejects_invalid_bracket(sigma_min, sigma_max):
    with pytest.raises(ValueError, match="0 < sigma_min < sigma_max"):
        implied_volatility(10, 0.05, 1, 100, 100, "call", sigma_min=sigma_min, sigma_max=sigma_max)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize(
    "sigma,tau,bracket,message",
    [(6.0, 0.01, {"sigma_max": 8.0}, "above sigma_max"),
     (5e-9, 1.0, {"sigma_min": 1e-10}, "below sigma_min")],
)
def test_outside_default_bracket_can_be_recovered(option_type, sigma, tau, bracket, message):
    price = black_scholes_price(sigma, 0, tau, 100, 100, option_type)
    with pytest.raises(ValueError, match=message):
        implied_volatility(price, 0, tau, 100, 100, option_type)
    recovered = implied_volatility(price, 0, tau, 100, 100, option_type, **bracket)
    assert recovered == pytest.approx(sigma, abs=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.1, 0.8])
def test_accepts_bracket_endpoint_roots(option_type, sigma):
    price = black_scholes_price(sigma, 0.05, 1, 100, 100, option_type)
    assert implied_volatility(
        price, 0.05, 1, 100, 100, option_type, sigma_min=0.1, sigma_max=0.8
    ) == sigma
