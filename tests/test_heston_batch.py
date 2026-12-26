import numpy as np
import pytest

from pricing_hedging import heston_call_batch, heston_greeks, heston_price


MODEL = dict(kappa=2., theta=.04, xi=.3, rho=-.7, K=100., r=.03)


@pytest.mark.parametrize("tau", [1/12, 1/52])
def test_call_batch_matches_scalar_wings_and_zero_variance(tau):
    spots = np.array([65., 100., 150.])
    variances = np.array([.16, 0., .04])
    batch = heston_call_batch(S0=spots, v0=variances, tau=tau, **MODEL)
    for i, spot in enumerate(spots):
        terms = dict(S0=spot, v0=variances[i], tau=tau, option_type="call", **MODEL)
        reference = heston_greeks(**terms)
        assert batch["price"][i] == pytest.approx(heston_price(**terms), abs=1e-7)
        assert batch["delta"][i] == pytest.approx(reference["delta"], abs=1e-5)
        assert batch["variance_sensitivity"][i] == pytest.approx(
            reference["variance_sensitivity"], abs=1e-3
        )


def test_frozen_variance_and_delta_only():
    terms = dict(S0=[90., 110.], v0=.04, tau=.5, **MODEL)
    result = heston_call_batch(**terms, delta_only=True)
    assert set(result) == {"delta"}
    np.testing.assert_allclose(result["delta"], heston_call_batch(**terms, refined=True)["delta"],
                               atol=1e-9)
    with pytest.raises(ValueError):
        heston_call_batch(**(terms | {"v0": [-.01, .04]}))
