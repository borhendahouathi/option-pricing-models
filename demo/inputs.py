"""Shared validation for demo query parameters."""

from math import isfinite


LIMITS = {
    "spot": ("Spot", 0.01, 1_000_000),
    "strike": ("Strike", 0.01, 1_000_000),
    "maturity": ("Maturity", 0.01, 10),
    "rate": ("Rate", -25, 50),
    "volatility": ("Volatility", 1, 200),
}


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


def read_heston(query):
    return dict(
        v0=number(query, "v0", "Initial variance", 0, 4),
        theta=number(query, "theta", "Long-run variance", 0, 4),
        kappa=number(query, "kappa", "Mean reversion", 0, 50),
        xi=number(query, "xi", "Volatility of variance", 0, 5),
        rho=number(query, "rho", "Correlation", -1, 1),
    )
