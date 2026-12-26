from math import exp, expm1, sqrt

import pytest

from pricing_hedging.greeks import (
    black_scholes_greeks,
    heston_greeks,
    minimum_variance_hedge_ratio,
)
from pricing_hedging.heston import heston_price


PARAMS = dict(S0=100., K=100., r=.03, tau=1., v0=.04, kappa=2., theta=.04, xi=.3, rho=-.7)


@pytest.mark.parametrize("v0", [0., 1e-8, .04])
def test_dividend_adjusted_greek_parity(v0):
    params = PARAMS | dict(v0=v0, q=.015)
    call = heston_greeks(**params, option_type="call")
    put = heston_greeks(**params, option_type="put")
    assert call["delta"] - put["delta"] == pytest.approx(exp(-.015), abs=1e-8)
    for key in ("gamma", "variance_sensitivity"):
        assert call[key] == pytest.approx(put[key], abs=1e-7)


@pytest.mark.parametrize("v0", [0., .04])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_deterministic_variance_chain_rule(v0, kind):
    actual = heston_greeks(**(PARAMS | dict(xi=0., v0=v0)), option_type=kind)
    weight = -expm1(-2.) / 2.
    sigma = sqrt(.04 + (v0 - .04) * weight)
    bs = black_scholes_greeks(sigma, .03, 1., 100., 100., kind)
    assert actual["delta"] == pytest.approx(bs["delta"])
    assert actual["gamma"] == pytest.approx(bs["gamma"])
    assert actual["variance_sensitivity"] == pytest.approx(bs["vega"] * weight / (2 * sigma))


@pytest.mark.parametrize("factor", [.5, 2.])
def test_stability_across_bumps(factor):
    params = PARAMS | dict(option_type="call")
    actual = heston_greeks(**params)
    ds, dv = .01 * factor, .00004 * factor
    up = heston_price(**(params | dict(S0=100 + ds)))
    down = heston_price(**(params | dict(S0=100 - ds)))
    higher = heston_price(**(params | dict(v0=.04 + dv)))
    lower = heston_price(**(params | dict(v0=.04 - dv)))
    assert actual["delta"] == pytest.approx((up - down) / (2 * ds))
    assert actual["gamma"] == pytest.approx((up + down - 2 * heston_price(**params)) / ds**2)
    assert actual["variance_sensitivity"] == pytest.approx((higher - lower) / (2 * dv))


@pytest.mark.parametrize("changes", [dict(tau=0.), dict(r=0., v0=0., theta=0.)])
def test_undefined_greeks(changes):
    with pytest.raises(ValueError):
        heston_greeks(**(PARAMS | changes), option_type="call")


def test_minimum_variance_hedge_ratio():
    assert minimum_variance_hedge_ratio(100, .3, -.7, .6, 40) == pytest.approx(.516)
    assert minimum_variance_hedge_ratio(100, .3, 0, .6, 40) == .6
    with pytest.raises(ValueError):
        minimum_variance_hedge_ratio(0, .3, -.7, .6, 40)
