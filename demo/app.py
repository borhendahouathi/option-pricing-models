"""Local web demo for the pricing_hedging library."""

import json
from math import sqrt
from pathlib import Path
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server

from pricing_hedging import (
    black_scholes_greeks,
    black_scholes_price,
    crr_price,
    heston_price,
    heston_greeks,
    minimum_variance_hedge_ratio,
    monte_carlo_price,
)
from demo.hedging import hedge_experiment
from demo.inputs import LIMITS, number, read_contract, read_heston
from demo.experiments import price_curves

ASSETS = {
    "/": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/hedging.js": ("hedging.js", "text/javascript"),
    "/charts.js": ("charts.js", "text/javascript"),
}
TREE_STEPS = 500
MONTE_CARLO_PATHS = 100_000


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


def heston_metrics(query):
    option = read_contract(query)
    model = read_heston(query)
    try:
        price = heston_price(**model, **option)
        greeks = heston_greeks(**model, **option)
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    ratio = minimum_variance_hedge_ratio(
        option["S0"], model["xi"], model["rho"],
        greeks["delta"], greeks["variance_sensitivity"],
    )
    return dict(price=price, hedge=ratio, **greeks)


API = {"/api/price": calculate, "/api/hedge": hedge_experiment, "/api/heston": heston_metrics}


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
            query = parse_qs(environ["QUERY_STRING"], max_num_fields=20)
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
