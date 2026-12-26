"""Reconcile the demo's short-option ledger against cash and stock trades."""

import json
from math import exp
from urllib.parse import urlencode

import numpy as np
import pytest

from demo.app import application
from demo.hedging import _call_delta
from pricing_hedging import heston_greeks


def request(**changes):
    inputs = dict(
        spot=100, strike=100, maturity=1, rate=5, option_type="call",
        model="matched", volatility=20, realized=30, assumed=20, steps=12,
        path=1, v0=.04, kappa=2, theta=.04, xi=.3, rho=-.7,
    )
    env = dict(PATH_INFO="/api/hedge", REQUEST_METHOD="GET",
               QUERY_STRING=urlencode(inputs | changes))
    statuses = []
    body = application(env, lambda status, headers: statuses.append(status))
    return statuses[0], json.loads(b"".join(body))


@pytest.mark.parametrize("model,kind,path", [
    ("matched", "put", 2000), ("mismatch", "call", 1), ("heston", "call", 2),
])
def test_selected_path_finances_every_trade(model, kind, path):
    status, data = request(model=model, option_type=kind, path=path)
    assert status == "200 OK", data.get("error")
    assert data["path_index"] == path
    terminal = data["path"]["spot"][-1]
    payoff = max((terminal - 100) * (1 if kind == "call" else -1), 0)
    assert data["payoff"] == pytest.approx(payoff)
    for strategy, sample in zip(data["strategies"], data["pnl"], strict=True):
        cash, shares, time = data["premium"], 0., 0.
        for row in strategy["ledger"]:
            cash *= exp(.05 * (row["time"] - time))
            time = row["time"]
            cash -= row["trade"] * row["spot"]
            shares += row["trade"]
            assert row["cash"] == pytest.approx(cash, abs=1e-8)
            assert row["shares"] == pytest.approx(shares, abs=1e-9)
            assert row["portfolio"] == pytest.approx(cash + shares * row["spot"], abs=1e-8)
            assert row["pnl"] == pytest.approx(row["portfolio"] - row["option"], abs=1e-8)
        assert time == pytest.approx(1.)
        assert shares == pytest.approx(0., abs=1e-9)
        assert cash - payoff == pytest.approx(sample[path - 1], abs=1e-8)
        assert strategy["example"] == pytest.approx(cash - payoff, abs=1e-8)
        assert strategy["trading_gain"] == pytest.approx(cash - data["premium"] * exp(.05), abs=1e-8)
        assert strategy["rmse"] == pytest.approx(np.sqrt(np.mean(np.square(sample))))
        assert strategy["loss_probability"] == pytest.approx(np.mean(np.array(sample) < 0))


def test_original_short_call_example_and_path_switch():
    _, first = request(model="mismatch")
    _, second = request(model="mismatch", path=2)
    assert first["pnl"] == second["pnl"]
    assert first["path"]["spot"] != second["path"]["spot"]
    assert first["payoff"] == 0
    assert [s["example"] for s in first["strategies"]] == pytest.approx(
        [10.98639645, -3.21552472, -.96520087]
    )


def test_compare_uses_same_heston_market_and_reconciles_trades():
    status, data = request(model="compare", path=2)
    assert status == "200 OK"
    _, original = request(model="heston", path=2)
    assert data["path"] == original["path"]
    bs, heston, minimum = data["strategies"]
    assert heston["example"] == pytest.approx(original["strategies"][1]["example"])
    assert bs["ledger"][0]["shares"] != pytest.approx(heston["ledger"][0]["shares"])
    assert minimum["ledger"][0]["shares"] < heston["ledger"][0]["shares"]
    for strategy in data["strategies"]:
        ledger = strategy["ledger"]
        assert len(ledger) == 13
        cash = data["premium"]
        previous = 0.
        for row, reference in zip(ledger, heston["ledger"], strict=True):
            for key in ("time", "spot", "option"):
                assert row[key] == reference[key]
            cash = cash * exp(.05 * (row["time"] - previous)) - row["trade"] * row["spot"]
            previous = row["time"]
        assert cash - data["payoff"] == pytest.approx(strategy["example"])
        assert ledger[-1]["pnl"] == pytest.approx(strategy["example"])


def test_constant_variance_put_hedges_agree():
    status, data = request(model="compare", option_type="put", xi=0, steps=4)
    assert status == "200 OK"
    values = [strategy["example"] for strategy in data["strategies"]]
    np.testing.assert_allclose(values, values[0], atol=1e-8)


@pytest.mark.parametrize("changes", [{"path": 0}, {"path": 1.5}, {"path": 2001}, {"model": "bad"}])
def test_invalid_selections(changes):
    status, data = request(**changes)
    assert status == "400 Bad Request"
    assert data["error"]


@pytest.mark.parametrize("tau", [1., .04])
def test_batched_hedge_targets_match_price_derivatives(tau):
    model = dict(kappa=2., theta=.04, xi=.3, rho=-.7)
    spots = np.array([85., 100., 110.])
    variances = np.array([.04, .01, .09])
    targets = _call_delta(spots, variances, tau, 100., .05, model)
    reference = [
        heston_greeks(**model, v0=v, S0=s, K=100., r=.05, tau=tau, option_type="call")["delta"]
        for s, v in zip(spots, variances)
    ]
    np.testing.assert_allclose(targets, reference, atol=1e-5)
