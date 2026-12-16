from math import exp, expm1, sqrt

import pytest

from pricing_hedging import black_scholes_price, heston_price


DEFAULT = dict(v0=.04, kappa=2., theta=.04, xi=.30, rho=-.70,
               r=.03, q=0., tau=1., K=100., S0=100., option_type="call")


@pytest.mark.parametrize("changes,reference", [
    ({}, 9.242521073959),
    ({"option_type": "put"}, 6.287074428810),
    ({"K": 80}, 23.689771437130),
    ({"K": 120}, 1.838020432997),
    ({"xi": .90}, 8.191248739343),  # Feller condition is not required.
    ({"v0": .025, "kappa": .8, "theta": .10, "xi": .45, "rho": .60,
      "r": -.01, "q": .025, "tau": 2, "K": 120}, 6.576342199605),
    ({"v0": .09, "kappa": 3, "xi": .55, "rho": -.95, "r": .04,
      "q": .012, "tau": 5, "K": 80, "option_type": "put"}, 5.069421776616),
    ({"kappa": 1, "theta": .05, "xi": .6, "rho": .9, "r": .02,
      "q": .03, "tau": 10}, 18.782160814860),
])
def test_matches_quantlib_reference(changes, reference):
    # QuantLib 1.44 AnalyticHestonEngine, 144 integration nodes, Actual365Fixed.
    assert heston_price(**(DEFAULT | changes)) == pytest.approx(reference, abs=1e-8, rel=0)


def test_dividend_adjusted_put_call_parity():
    args = DEFAULT | dict(q=.025, r=-.01, tau=2, K=120)
    call = heston_price(**args)
    put = heston_price(**(args | {"option_type": "put"}))
    assert call - put == pytest.approx(100 * exp(-.025 * 2) - 120 * exp(.01 * 2))


@pytest.mark.parametrize("kappa", [0., 1e-10, 2.])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_deterministic_variance_uses_exact_average(kappa, option_type):
    tau, v0, theta = 1.5, .09, .04
    weight = -expm1(-kappa * tau) / (kappa * tau) if kappa else 1.
    sigma = sqrt(theta + (v0 - theta) * weight)
    args = DEFAULT | dict(v0=v0, theta=theta, xi=0., kappa=kappa,
                          tau=tau, q=.01, option_type=option_type)
    expected = black_scholes_price(sigma, .03, tau, 100, 100 * exp(-.01 * tau), option_type)
    assert heston_price(**args) == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("xi", [0., 1e-9])
def test_constant_variance_black_scholes_limit(xi):
    assert heston_price(**(DEFAULT | {"xi": xi})) == pytest.approx(
        black_scholes_price(.20, .03, 1, 100, 100, "call"), abs=1e-7, rel=0
    )


@pytest.mark.parametrize("kind,value", [("call", 5.), ("put", 0.)])
def test_at_expiry(kind, value):
    assert heston_price(**(DEFAULT | dict(tau=0, K=95, option_type=kind))) == value


@pytest.mark.parametrize("kappa,theta", [(2., 0.), (0., .04)])
def test_zero_variance_is_absorbing_without_positive_drift(kappa, theta):
    args = DEFAULT | dict(v0=0., kappa=kappa, theta=theta, xi=.9)
    assert heston_price(**args) == pytest.approx(100 - 100 * exp(-.03))


@pytest.mark.parametrize("rho", [-1., 1.])
def test_perfect_correlation_supported(rho):
    price = heston_price(**(DEFAULT | {"rho": rho}))
    assert 100 - 100 * exp(-.03) < price < 100


@pytest.mark.parametrize("field,bad", [
    ("v0", -.01), ("kappa", -1), ("theta", -.01), ("xi", -.2),
    ("rho", 1.01), ("tau", -1), ("K", 0), ("S0", -1),
    ("q", float("inf")), ("r", float("nan")), ("v0", True),
    ("option_type", "straddle"),
])
def test_invalid_inputs(field, bad):
    with pytest.raises(ValueError):
        heston_price(**(DEFAULT | {field: bad}))
