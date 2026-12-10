import numpy as np
import pytest

from pricing_hedging import simulate_gbm_paths, simulate_heston_paths


PARAMS = dict(
    S0=100, drift=0.03, v0=0.04, kappa=2.0, theta=0.04,
    xi=0.50, rho=-0.70, tau=1.0, N=64, n_paths=32, seed=42,
)


def test_shapes_initial_values_and_nonnegative_variance():
    times, stock, variance = simulate_heston_paths(**PARAMS)
    np.testing.assert_array_equal(times, np.linspace(0, 1, 65))
    assert stock.shape == variance.shape == (32, 65)
    np.testing.assert_array_equal(stock[:, 0], np.full(32, 100))
    np.testing.assert_array_equal(variance[:, 0], np.full(32, 0.04))
    assert np.all(np.isfinite(stock) & (stock > 0))
    assert np.all(np.isfinite(variance) & (variance >= 0))
    assert np.any(variance[:, 1:] != PARAMS["v0"])


def test_same_seed_replays_both_paths():
    first = simulate_heston_paths(**PARAMS)
    repeated = simulate_heston_paths(**PARAMS)
    different = simulate_heston_paths(**(PARAMS | {"seed": 43}))
    for left, right in zip(first, repeated):
        np.testing.assert_array_equal(left, right)
    assert not np.array_equal(first[1], different[1])
    assert not np.array_equal(first[2], different[2])


def test_constant_variance_matches_seeded_gbm():
    params = PARAMS | {"xi": 0.0, "theta": 0.09, "v0": 0.09}
    times, stock, variance = simulate_heston_paths(**params)
    gbm_times, gbm_stock = simulate_gbm_paths(
        S0=params["S0"], drift=params["drift"], sigma=0.3, tau=params["tau"],
        N=params["N"], n_paths=params["n_paths"], seed=params["seed"],
    )
    np.testing.assert_array_equal(times, gbm_times)
    np.testing.assert_array_equal(variance, np.full_like(variance, 0.09))
    np.testing.assert_allclose(stock, gbm_stock, rtol=2e-14)


@pytest.mark.parametrize("rho", [-1.0, -0.7, 0.0, 1.0])
def test_one_step_correlated_shocks(rho):
    params = PARAMS | {"rho": rho, "N": 1, "tau": 0.125}
    _, stock, variance = simulate_heston_paths(**params)
    rng = np.random.default_rng(params["seed"])
    z_stock, z_independent = rng.standard_normal((2, params["n_paths"]))
    z_variance = rho * z_stock + np.sqrt(1 - rho**2) * z_independent
    diffusion = np.sqrt(params["v0"] * params["tau"])
    expected_stock = params["S0"] * np.exp(
        (params["drift"] - params["v0"] / 2) * params["tau"] + diffusion * z_stock
    )
    expected_variance = np.maximum(0, params["v0"] + params["xi"] * diffusion * z_variance)
    np.testing.assert_allclose(stock[:, 1], expected_stock)
    np.testing.assert_allclose(variance[:, 1], expected_variance)


def test_deterministic_variance_mean_reverts_when_xi_is_zero():
    params = PARAMS | {"xi": 0.0, "v0": 0.09, "theta": 0.04}
    times, _, variance = simulate_heston_paths(**params)
    step = times[1] - times[0]
    expected = params["theta"] + (params["v0"] - params["theta"]) * (
        1 - params["kappa"] * step
    ) ** np.arange(params["N"] + 1)
    np.testing.assert_allclose(variance, np.broadcast_to(expected, variance.shape))


def test_truncation_does_not_project_the_internal_state():
    # The first raw variance is negative enough to stay so after one drift
    # step. Projecting it to zero internally would yield +0.04 at step two.
    params = PARAMS | {"xi": 1, "rho": 1, "kappa": 1, "tau": 2, "N": 2,
                       "n_paths": 1, "seed": 4}
    _, stock, variance = simulate_heston_paths(**params)
    z = np.random.default_rng(4).standard_normal()
    assert 0.04 + 0.20 * z < -0.04
    np.testing.assert_array_equal(variance[0], [0.04, 0, 0])
    assert stock[0, 2] == pytest.approx(stock[0, 1] * np.exp(params["drift"]))


def test_zero_horizon_returns_constant_paths():
    times, stock, variance = simulate_heston_paths(**(PARAMS | {"tau": 0.0}))
    np.testing.assert_array_equal(times, np.zeros(65))
    np.testing.assert_array_equal(stock, np.full((32, 65), 100))
    np.testing.assert_array_equal(variance, np.full((32, 65), 0.04))


@pytest.mark.parametrize(("key", "value", "error"), [
    ("S0", 0, ValueError), ("drift", float("inf"), ValueError),
    ("v0", -0.1, ValueError), ("kappa", -1, ValueError),
    ("theta", -0.1, ValueError), ("xi", -1, ValueError),
    ("rho", -1.01, ValueError), ("rho", 1.01, ValueError),
    ("tau", -1, ValueError),
    ("N", 0, ValueError), ("N", 2.5, TypeError),
    ("n_paths", 0, ValueError), ("n_paths", True, TypeError),
])
def test_invalid_inputs(key, value, error):
    with pytest.raises(error, match=key):
        simulate_heston_paths(**(PARAMS | {key: value}))
