"""Black–Scholes scenarios for the interactive price charts."""

import numpy as np

from pricing_hedging import black_scholes_price


def price_curves(option, vega, current_price):
    """Sweep volatility or strike while holding the other inputs fixed."""
    sigma = option["sigma"]
    strike = option["K"]
    spot = option["S0"]
    volatilities = np.unique(np.append(np.linspace(0, max(0.6, 1.5 * sigma), 61), sigma))
    low_strike, high_strike = sorted((strike, spot))
    strikes = np.unique(np.append(np.linspace(0.7 * low_strike, 1.3 * high_strike, 61), [strike, spot]))
    bumped_price = black_scholes_price(**(option | {"sigma": sigma + 0.01}))
    return {
        "volatility": {
            "x": (100 * volatilities).tolist(),
            "current": 100 * sigma,
            "series": [{
                "label": option["option_type"].capitalize(),
                "values": [black_scholes_price(**(option | {"sigma": value})) for value in volatilities],
            }],
            "actual_change": bumped_price - current_price,
            "vega_change": vega / 100,
        },
        "strike": {
            "x": strikes.tolist(),
            "current": strike,
            "spot": spot,
            "series": [
                {"label": kind.capitalize(), "values": [
                    black_scholes_price(**(option | {"K": value, "option_type": kind}))
                    for value in strikes
                ]}
                for kind in ("call", "put")
            ],
        },
    }
