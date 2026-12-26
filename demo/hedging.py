"""Self-financing hedge comparisons and a pathwise short-option ledger."""

from functools import lru_cache
from math import exp, sqrt

import numpy as np
from scipy.special import ndtr

from demo.inputs import number, read_contract, read_heston
from pricing_hedging import (
    black_scholes_greeks, black_scholes_price, discrete_delta_hedge, heston_price,
    heston_greeks, implied_volatility, minimum_variance_hedge_ratio,
    simulate_gbm_paths, simulate_heston_paths,
)
from pricing_hedging.heston import _average_variance


def _call_delta(spot, variance, tau, strike, rate, model):
    """Stock-numeraire exercise probability by Fourier sine expansion.

    Under the stock numeraire, log-forward drift changes to +v/2 and
    variance drift to kappa*theta - (kappa-rho*xi)*v. Expand 1{x>0}
    on [-L,L] in odd sine modes and take expectations using the affine
    characteristic function. Each mode is shared across the current paths.
    """
    kappa, theta, xi, rho = (model[name] for name in ("kappa", "theta", "xi", "rho"))
    x = np.log(spot / strike) + rate * tau
    integrated = _average_variance(variance, kappa, theta, tau) * tau
    if xi < 1e-7:
        return ndtr((x + integrated / 2) / np.sqrt(integrated))

    # Keep narrow, low-variance distributions on their own integration grid.
    result = np.empty_like(x)
    buckets = np.floor(np.log2(np.maximum(integrated, 1e-15)) / 3)
    for bucket in np.unique(buckets):
        select = buckets == bucket
        v = variance[select, None]
        log_forward = x[select, None]
        total = integrated[select].max()
        # Deep in/out-of-the-money strikes otherwise drive up the number
        # of modes for every near-expiry contract in the same bucket.
        tail = 12 * sqrt(total) + total + 10 * xi * tau / (1 + kappa * tau / 2)
        log_forward = np.clip(log_forward, -tail, tail)
        width = np.max(np.abs(log_forward)) + tail
        probability = np.full(len(v), .5)
        for start in range(1, 16384, 256):
            modes = np.arange(start, start + 256, 2)
            u = modes * np.pi / (2 * width)
            b = kappa - rho * xi * (1 + 1j * u)
            term = u**2 - 1j * u
            d = np.sqrt(b**2 + xi**2 * term)
            h = -np.expm1(-d * tau) / (2 * d)
            ratio = -term / (b + d)
            correction = xi**2 * ratio * h
            c = kappa * theta * (ratio * tau - 2 * np.log1p(correction) / xi**2)
            coefficient = -term * h / (1 + correction)
            magnitude = np.exp(c.real + coefficient.real * v)
            phase = c.imag + coefficient.imag * v + u * log_forward
            probability += (2 / np.pi) * (magnitude * np.sin(phase) / modes).sum(axis=1)
            if np.max(magnitude[:, -1]) < 1e-9:
                break
        else:
            raise ValueError("Heston delta did not converge. Try a higher long-run variance or lower xi.")
        if not np.all(np.isfinite(probability) & (probability >= -1e-6) & (probability <= 1 + 1e-6)):
            raise ValueError("Heston delta is outside its bounds. Try less extreme parameters.")
        result[select] = np.clip(probability, 0, 1)
    return result


@lru_cache(maxsize=1)
def _scenario(S0, K, tau, r, option_type, realized, assumed, params):
    """Share paths and hedge targets across path selection and frequency changes."""
    if not params:
        times, stock = simulate_gbm_paths(S0, r, realized, tau, 252, 2000, seed=42)
        hedge = discrete_delta_hedge(stock, times, r, assumed, K, option_type)
        return times, stock, None, hedge["shares"][:, :-1]

    model = dict(params)
    if model["v0"] <= 0 or model["kappa"] * model["theta"] <= 0:
        raise ValueError("For the Heston experiment use positive v0, kappa and theta.")
    times, stock, variance = simulate_heston_paths(S0, r, **model, tau=tau, N=252,
                                                  n_paths=512, seed=42)
    targets = np.empty((len(stock), 252))
    for i, t in enumerate(times[:-1]):
        targets[:, i] = _call_delta(stock[:, i], variance[:, i], tau - t, K, r, model)
    if option_type == "put":
        targets -= 1
    return times, stock, variance, targets


def _strategy(label, indices, spot, times, marks, deltas, premium, rate, payoff, path, hedge):
    """Accrue interest before each trade, liquidate before paying the claim."""
    cash = np.full(len(spot), premium)
    shares = np.zeros(len(spot))
    previous = 0.
    ledger = []
    for i in indices:
        t = times[i]
        expiry = i == len(times) - 1
        cash *= exp(rate * (t - previous))
        delta = None if expiry else deltas[path, i]
        target = deltas[:, i] if hedge and not expiry else np.zeros(len(spot))
        trade = target - shares
        cash -= trade * spot[:, i]
        shares = target
        portfolio = shares[path] * spot[path, i] + cash[path]
        ledger.append(dict(time=t, spot=spot[path, i], option=marks[i], delta=delta,
                           shares=shares[path], trade=trade[path], cash=cash[path],
                           portfolio=portfolio, pnl=portfolio - marks[i]))
        previous = t

    pnl = cash - payoff
    stats = dict(label=label, example=pnl[path], ledger=ledger,
                 trading_gain=cash[path] - premium * exp(rate * times[-1]))
    if len(pnl) > 1:
        stats.update(mean=float(pnl.mean()), std=float(pnl.std(ddof=1)),
                     loss_probability=float(np.mean(pnl < 0)), rmse=sqrt(np.mean(pnl**2)))
    return stats, pnl.tolist()


def _compare_path(option, params, times, stock, variance, targets, marks, path, steps):
    """Rebalance three short-option hedges on the same observed dates."""
    dates = np.arange(0, 253, 252 // steps)
    spots = stock[path:path + 1, dates]
    prices = np.asarray(marks)[dates]
    delta = targets[path:path + 1, dates[:-1]]
    implied_delta = np.empty_like(delta)
    minimum = np.empty_like(delta)
    previous = 0.
    failures = 0
    for j, i in enumerate(dates[:-1]):
        contract = option | {"S0": float(stock[path, i]), "tau": option["tau"] - times[i]}
        try:
            sigma = implied_volatility(prices[j], **contract)
        except ValueError:
            # At the price bounds no positive finite IV is identified.
            failures += 1
        else:
            previous = black_scholes_greeks(sigma=sigma, **contract)["delta"]
        implied_delta[0, j] = previous
        state = params | {"v0": float(variance[path, i])}
        sensitivity = heston_greeks(**state, **contract)["variance_sensitivity"]
        minimum[0, j] = minimum_variance_hedge_ratio(
            contract["S0"], params["xi"], params["rho"], delta[0, j], sensitivity
        )

    strategies = []
    for label, holdings in (("Black–Scholes delta", implied_delta),
                            ("Heston delta", delta), ("Minimum variance", minimum)):
        result, _ = _strategy(label, range(len(dates)), spots, times[dates], prices,
                              holdings, prices[0], option["r"], prices[-1:], 0, True)
        strategies.append(result)
    return strategies, failures


def hedge_experiment(query):
    """Compare hedges on identical simulated paths using one sale premium."""
    option = read_contract(query)
    model = query.get("model", ["mismatch"])[0]
    if model not in {"matched", "mismatch", "heston", "compare"}:
        raise ValueError("Choose a supported hedging model.")
    steps = number(query, "steps", "Hedge intervals", 4, 252 if model == "compare" else 126)
    if steps not in {4, 12, 21, 63, 126, 252}:
        raise ValueError("Choose an available hedge frequency.")
    steps = int(steps)
    params = {}
    if model in {"heston", "compare"}:
        params = read_heston(query)
        realized = assumed = pricing = None
    else:
        pricing = number(query, "volatility", "Pricing volatility", 1, 200) / 100
        realized = assumed = pricing
        if model == "mismatch":
            realized = number(query, "realized", "Realized volatility", 1, 200) / 100
            assumed = number(query, "assumed", "Hedge volatility", 1, 200) / 100
    index = number({"path": query.get("path", ["1"])}, "path", "Path", 1, 512 if params else 2000)
    if not index.is_integer():
        raise ValueError("Choose a whole path number.")
    path = int(index) - 1
    times, stock, variance, targets = _scenario(**option, realized=realized, assumed=assumed,
                                               params=tuple(params.items()))
    sign = 1 if option["option_type"] == "call" else -1
    payoff = np.maximum(sign * (stock[:, -1] - option["K"]), 0.)
    marks = np.empty_like(times)
    mark_stride = 252 // steps if model == "compare" else 1
    for i in range(0, len(times) - 1, mark_stride):
        t = times[i]
        current = option | {"tau": option["tau"] - t, "S0": float(stock[path, i])}
        if params:
            state = params | {"v0": float(variance[path, i])}
            try:
                marks[i] = heston_price(**current, **state)
            except RuntimeError as error:
                raise ValueError(str(error)) from error
        else:
            marks[i] = black_scholes_price(sigma=realized, **current)
    marks[-1] = payoff[path]
    fair = marks[0]
    premium = fair if params else black_scholes_price(sigma=pricing, **option)
    growth = exp(option["r"] * option["tau"])
    strategies, distributions = [], []
    failures = 0
    schedules = (("No hedge", 1, False), (f"{steps} intervals", 252 // steps, True),
                 ("252 intervals", 1, True))
    if model == "compare":
        try:
            strategies, failures = _compare_path(
                option, params, times, stock, variance, targets, marks, path, steps
            )
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        schedules = ()
    for label, stride, hedge in schedules:
        stats, pnl = _strategy(label, range(0, 253, stride), stock, times, marks, targets,
                               premium, option["r"], payoff, path, hedge)
        strategies.append(stats)
        distributions.append(pnl)
    return dict(model=model, premium=premium, fair_premium=fair, iv_failures=failures,
                expected_pnl=(premium - fair) * growth, pricing_volatility=pricing,
                hedge_volatility=assumed, payoff=payoff[path], premium_at_expiry=premium * growth,
                path_index=path + 1, n_paths=len(stock), strategies=strategies, pnl=distributions,
                path=dict(time=times.tolist(), spot=stock[path].tolist(), strike=option["K"]))
