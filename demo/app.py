"""Local web demo for the pricing_hedging library."""

import json
from math import exp, isfinite, sqrt
from pathlib import Path
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server

import numpy as np

from pricing_hedging import (
    black_scholes_greeks,
    black_scholes_price,
    crr_price,
    discrete_delta_hedge,
    monte_carlo_price,
    simulate_gbm_paths,
)
from demo.experiments import price_curves

ASSETS = {
    "/": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/charts.js": ("charts.js", "text/javascript"),
}
LIMITS = {
    "spot": ("Spot", 0.01, 1_000_000),
    "strike": ("Strike", 0.01, 1_000_000),
    "maturity": ("Maturity", 0.01, 10),
    "rate": ("Rate", -25, 50),
    "volatility": ("Volatility", 1, 200),
}
TREE_STEPS = 500
MONTE_CARLO_PATHS = 100_000


def number(query, key, label, lower, upper):
    try:
        value = float(query[key][0])
    except (KeyError, ValueError):
        raise ValueError(f"{label} must be a number.") from None
    if not isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{label} must be between {lower:g} and {upper:g}.")
    return value


def read_contract(query):
    values = {
        key: number(query, key, *LIMITS[key])
        for key in ("spot", "strike", "maturity", "rate")
    }
    option_type = query.get("option_type", [""])[0]
    if option_type not in {"call", "put"}:
        raise ValueError("Choose a call or put.")

    return dict(
        S0=values["spot"], K=values["strike"], tau=values["maturity"],
        r=values["rate"] / 100,
        option_type=option_type,
    )


def calculate(query):
    """Price a European option from the demo's display units."""
    option = read_contract(query)
    option["sigma"] = number(query, "volatility", *LIMITS["volatility"]) / 100
    benchmark = black_scholes_price(**option)
    estimate = monte_carlo_price(n_paths=MONTE_CARLO_PATHS, seed=42, **option)
    greeks = black_scholes_greeks(**option)
    step_time = option["tau"] / TREE_STEPS
    crr_is_valid = abs(option["r"]) * sqrt(step_time) <= option["sigma"]
    return {
        "black_scholes": benchmark,
        "crr": crr_price(N=TREE_STEPS, **option) if crr_is_valid else None,
        "monte_carlo": estimate,
        "greeks": greeks,
        "curves": price_curves(option, greeks["vega"], benchmark),
    }


def hedge_experiment(query):
    """Compare two self-financing hedges and a cash-only short position."""
    option = read_contract(query)
    realized_sigma = number(query, "realized", "Realized volatility", 1, 200) / 100
    hedge_sigma = number(query, "assumed", "Hedge volatility", 1, 200) / 100
    pricing_sigma = number(query, "volatility", "Pricing volatility", 1, 200) / 100
    premium = black_scholes_price(sigma=pricing_sigma, **option)
    steps = number(query, "steps", "Hedge intervals", 4, 126)
    fine_steps = 252
    if steps not in {4, 12, 21, 63, 126}:
        raise ValueError("Choose an available hedge frequency.")
    stride = fine_steps // int(steps)
    S0, K, tau, r, option_type = (option[key] for key in ("S0", "K", "tau", "r", "option_type"))
    times, paths = simulate_gbm_paths(S0, r, realized_sigma, tau, fine_steps, 2_000, seed=42)
    coarse = discrete_delta_hedge(paths[:, ::stride], times[::stride], r, hedge_sigma, K, option_type)
    fine = discrete_delta_hedge(paths, times, r, hedge_sigma, K, option_type)
    cash_growth = exp(r * tau)
    fair_premium = black_scholes_price(sigma=realized_sigma, **option)
    # Keep the actual sale proceeds fixed when changing the hedge model.
    # The library funds its hedge at the model price, so carry the difference
    # between that price and the sale proceeds in cash until expiry.
    funding_adjustment = (premium - fine["initial_option_price"]) * cash_growth
    pnl = [
        premium * cash_growth - fine["terminal_payoff"],
        coarse["hedging_error"] + funding_adjustment,
        fine["hedging_error"] + funding_adjustment,
    ]
    return {
        "premium": premium,
        "fair_premium": fair_premium,
        "expected_pnl": (premium - fair_premium) * cash_growth,
        "pricing_volatility": pricing_sigma,
        "hedge_volatility": hedge_sigma,
        "path": {"time": times.tolist(), "spot": paths[0].tolist(), "strike": K},
        "strategies": [
            {"label": label, "mean": float(values.mean()),
             "std": float(values.std(ddof=1)), "example": float(values[0])}
            for label, values in zip(("No hedge", f"{int(steps)} intervals", "252 intervals"), pnl)
        ],
        "pnl": [values.tolist() for values in pnl],
    }


API = {"/api/price": calculate, "/api/hedge": hedge_experiment}


def application(environ, start_response):
    path = environ["PATH_INFO"]
    headers = []
    if environ["REQUEST_METHOD"] != "GET":
        status, content_type, body = "405 Method Not Allowed", "text/plain", b"Use GET."
        headers.append(("Allow", "GET"))
    elif path in API:
        content_type = "application/json"
        headers.append(("Cache-Control", "no-store"))
        try:
            query = parse_qs(environ["QUERY_STRING"], max_num_fields=12)
            body = json.dumps(API[path](query), allow_nan=False).encode("utf-8")
            status = "200 OK"
        except ValueError as error:
            body = json.dumps({"error": str(error)}).encode("utf-8")
            status = "400 Bad Request"
    elif path in ASSETS:
        filename, content_type = ASSETS[path]
        body = Path(__file__).with_name(filename).read_bytes()
        headers.append(("Cache-Control", "no-store"))
        status = "200 OK"
    else:
        status, content_type, body = "404 Not Found", "text/plain", b"Page not found."

    start_response(status, headers + [
        ("Content-Type", f"{content_type}; charset=utf-8"),
        ("Content-Length", str(len(body))),
    ])
    return [body]


if __name__ == "__main__":
    with make_server("127.0.0.1", 8000, application) as server:
        print("Option pricing demo at http://127.0.0.1:8000", flush=True)
        server.serve_forever()
