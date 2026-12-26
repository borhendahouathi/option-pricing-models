"""Option pricing, Greeks, and discrete hedging for vanilla options."""

from .pricing import (
    black_scholes_price,
    build_binomial_tree,
    crr_price,
    monte_carlo_price,
    payoff,
)
from .simulation import simulate_gbm_paths, simulate_heston_paths
from .heston import heston_price
from .heston_batch import heston_call_batch
from .heston_calibration import heston_calibration
from .implied_volatility import implied_volatility
from .greeks import (
    black_scholes_greeks,
    heston_greeks,
    minimum_variance_hedge_ratio,
    discrete_delta_hedge,
    simulate_delta_hedge,
)
from .greeks_numeric import (
    discrete_pde_delta_hedge,
    interpolate_pde_delta,
    interpolate_pde_value,
    pde_greeks,
    pde_vega_rho,
    simulate_pde_delta_hedge,
)

__all__ = [
    "black_scholes_price",
    "heston_price",
    "heston_call_batch",
    "heston_calibration",
    "implied_volatility",
    "build_binomial_tree",
    "crr_price",
    "monte_carlo_price",
    "payoff",
    "simulate_gbm_paths",
    "simulate_heston_paths",
    "black_scholes_greeks",
    "heston_greeks",
    "minimum_variance_hedge_ratio",
    "discrete_delta_hedge",
    "simulate_delta_hedge",
    "pde_greeks",
    "interpolate_pde_value",
    "interpolate_pde_delta",
    "pde_vega_rho",
    "discrete_pde_delta_hedge",
    "simulate_pde_delta_hedge",
]
