import numpy as np
import pytest

from pricing_hedging.heston import heston_price
from pricing_hedging.heston_calibration import heston_calibration


MARKET = dict(S0=100., r=.03, q=.01)
TRUE = dict(v0=.04, kappa=2., theta=.05, xi=.35, rho=-.65)
START = dict(v0=.05, kappa=1.5, theta=.04, xi=.3, rho=-.5)


@pytest.fixture(scope="module")
def quotes():
    rows = []
    for tau in (1., .25):
        for strike in (110., 90., 100.):
            terms = dict(tau=tau, K=strike, option_type="put" if strike < 100 else "call")
            rows.append(terms | dict(market_price=heston_price(**TRUE, **MARKET, **terms)))
    return rows


@pytest.mark.parametrize("start,weighting", [(START, "price"), (None, "inverse_vega")])
def test_synthetic_repricing(quotes, start, weighting):
    fit = heston_calibration(quotes, **MARKET, initial_params=start, weighting=weighting)
    assert fit["success"], fit["message"]
    mids = np.array([row["market_price"] for row in quotes])
    np.testing.assert_allclose(fit["model_prices"], mids, rtol=0, atol=1e-4)
    np.testing.assert_allclose(fit["residuals"], fit["model_prices"] - mids)
    if weighting == "price":
        assert fit["objective"] == pytest.approx(fit["residuals"] @ fit["residuals"])


def test_inversion_failure_and_evaluation_limit(quotes):
    rows = [quotes[0] | {"market_price": 0.}, *quotes[1:]]
    fit = heston_calibration(rows, **MARKET, initial_params=START,
                             weighting="inverse_vega", max_nfev=1)
    assert not fit["success"] and fit["nfev"] == 1
    assert np.isfinite(fit["objective"])
    assert fit["objective"] >= (fit["residuals"][0] / .1)**2


@pytest.mark.parametrize("changes", [
    dict(market_price=np.nan), dict(market_price=101.), dict(K=0.),
    dict(tau=0.), dict(option_type="binary"), dict(r=.05),
])
def test_invalid_quotes(quotes, changes):
    with pytest.raises(ValueError):
        heston_calibration([quotes[0] | changes, *quotes[1:]], **MARKET)


def test_reject_duplicate_and_underidentified_rows(quotes):
    with pytest.raises(ValueError, match="one quote"):
        heston_calibration([*quotes, quotes[0]], **MARKET)
    with pytest.raises(ValueError, match="five"):
        heston_calibration(quotes[:4], **MARKET)
