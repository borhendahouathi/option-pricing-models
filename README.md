# Option Pricing Models

`pricing-hedging` is a Python library for pricing vanilla options, calculating Greeks, and simulating discrete delta hedges. It uses NumPy and SciPy and requires Python 3.10 or later.

## Version 0.1.1

- European Heston pricing and stock/variance path simulation.
- Heston delta, gamma, variance sensitivity and minimum-variance stock hedging.
- Batched European call prices and sensitivities, plus calibration to option quotes.
- Interactive Heston pricing and hedging comparisons, with trade-level P&L inspection.
- Pricing and verification notebooks and regression tests for the new methods.

## Interactive demo

From the repository root, install the library and start the local demo.

```sh
python -m pip install .
python -m demo.app
```

Open [the pricing lab](http://127.0.0.1:8000) to compare prices and Greeks for a European call or put. Use the price chart to vary volatility or strike while holding the other inputs fixed.

The hedging experiment compares a short option with no hedge and two delta-hedging schedules on the same simulated paths. Start with one Black–Scholes volatility, set separate pricing, simulated and hedge volatilities, or switch to Heston with simulated variance visible to the hedger. Select a path and strategy to inspect each trade. The premium with interest plus financed stock trading gains minus the settlement payoff equals terminal P&L. Before expiry the option liability is marked at the simulated market's model price.

Select **Heston · compare hedges** to see three P&L curves on one path.
All three use the same Heston premium, marks, trading dates and payoff.
Black–Scholes delta uses each quote's implied volatility and retains the
previous holding if inversion fails (initially zero). The Heston hedge
uses fixed-variance delta. The minimum-variance hedge adds the correlated
variance adjustment. Select a strategy to inspect its trades.

## Installation

Install version `v0.1.0` from GitHub with Git and pip:

```sh
python -m pip install "pricing-hedging @ git+https://github.com/borhendahouathi/option-pricing-models.git@v0.1.0"
```

The same requirement can go in another project's dependency list. To install from a local checkout, run `python -m pip install .` in the repository root.

## Quick start

```python
from pricing_hedging import (
    black_scholes_greeks,
    black_scholes_price,
    crr_price,
    implied_volatility,
    monte_carlo_price,
)

option = dict(S0=100, K=100, r=0.05, tau=1.0, option_type="call")

price = black_scholes_price(sigma=0.20, **option)
tree_price = crr_price(sigma=0.20, N=500, **option)
estimate = monte_carlo_price(sigma=0.20, n_paths=100_000, seed=42, **option)
greeks = black_scholes_greeks(sigma=0.20, **option)
iv = implied_volatility(market_price=price, **option)

print(f"Black–Scholes: {price:.4f}")
print(f"CRR tree:      {tree_price:.4f}")
print(f"Monte Carlo:   {estimate['price']:.4f} (SE {estimate['standard_error']:.4f})")
print(f"Delta:         {greeks['delta']:.4f}")
print(f"Implied vol:   {iv:.2%}")
```

`S0` is the current spot, `K` is the strike, and `tau` is the remaining maturity in years. Supply annualized volatility and the continuously compounded annual risk-free rate as decimals. The Black–Scholes, CRR, GBM and PDE methods assume a dividend-free underlying and constant rates and volatility. Heston models stochastic variance.

## Methods

| Method | European call and put | American call and put | Result |
| --- | --- | --- | --- |
| Black–Scholes | Yes | — | Closed-form price |
| Cox–Ross–Rubinstein (CRR) | Yes | Yes | Price and optional stock and option trees |
| Monte Carlo under GBM | Yes | — | Price estimate, standard error, and approximate 95% confidence interval |
| Heston (Fourier integration) | Yes | — | Vanilla calls and puts with stochastic variance |
| Finite differences | Yes | — | Price surface from explicit Euler, implicit Euler, or Crank–Nicolson |

Use `exercise="american"` with `crr_price` for early exercise. The package also provides analytical Black–Scholes Greeks, numerical Greeks from the PDE solvers, and Black–Scholes implied volatility from a European option premium. Theta is measured per year of calendar time. Vega and rho are per unit change in volatility and rate, respectively. Divide by 100 for a one-percentage-point change.

## Finite differences

```python
from pricing_hedging import interpolate_pde_value
from pricing_hedging.pde.crank_nickolson import crank_nicolson
from pricing_hedging.pde.grid import Makegrid

spots, maturities = Makegrid(Smax=400, T=1.0, M=200, N=200)
values = crank_nicolson(spots, maturities, K=100, r=0.05, sigma=0.20)
price = interpolate_pde_value(spots, maturities, values, spots=100, remaining=1.0)
print(f"Crank–Nicolson: {price:.4f}")
```

Each solver returns a surface whose rows correspond to remaining maturities and whose columns correspond to spot prices. The first row contains the payoff at expiry. The `explicit_euler` and `implicit_euler` functions live in the PDE modules of the same name and take the same arguments. For explicit Euler, use `check_explicit_stability` to check the time step for the chosen spot grid.

## Discrete delta hedging

`simulate_gbm_paths` generates paths for a given drift and volatility. Use `discrete_delta_hedge` on supplied paths or `simulate_delta_hedge` to simulate risk-neutral GBM paths and hedge them in one call. The simulation accepts separate realized and hedge volatilities so you can study volatility misspecification. The hedging error is the terminal value of the stock-and-cash portfolio minus the option payoff. The hedge assumes frictionless trading.

## Heston path simulation

Use `simulate_heston_paths` when you want volatility to change along each simulated stock path. For example, `v0 = 0.20**2` starts the stock at 20% annualized volatility; `theta` is the long-run variance rather than the long-run volatility.

```python
import numpy as np

from pricing_hedging import simulate_heston_paths

times, stock, variance = simulate_heston_paths(
    S0=100, drift=0.03, v0=0.20**2, kappa=2.0, theta=0.20**2,
    xi=0.30, rho=-0.70, tau=1.0, N=252, n_paths=1_000, seed=42,
)
print(times.shape, stock.shape, variance.shape)  # (253,) (1000, 253) (1000, 253)
print(f"Path 1: final stock {stock[0, -1]:.2f}, volatility {np.sqrt(variance[0, -1]):.2%}")
```

Rows are independent simulated paths and columns are time points, including time zero. `xi` controls the size of variance shocks and `rho` controls their correlation with stock shocks. Use `drift = r - q` for risk-neutral scenarios with constant rate `r` and dividend yield `q`. This is a grid approximation (log-Euler for stock, full-truncation Euler for variance), not an exact sampler. For European prices, use the separate pricer below.

## European Heston pricing

`heston_price` prices vanilla European calls and puts with constant rates and
continuous dividend yield `q` (default 0). Supply **risk-neutral** variance
parameters. This prices the discounted terminal payoff from the
[Heston characteristic function](https://doi.org/10.1093/rfs/6.2.327) using
one Fourier integral with a Black–Scholes control variate. It does not sample
paths, so there is no Monte Carlo noise or time-step bias. Numerical
integration still has an error tolerance; extreme inputs are not a validated
regime. If quadrature fails to converge, the function raises an error.

```python
from pricing_hedging import heston_price

call = heston_price(
    v0=0.04, kappa=2.0, theta=0.04, xi=0.30, rho=-0.70,
    r=0.03, tau=1.0, K=100.0, S0=100.0, option_type="call",
)
print(f"{call:.4f}")  # 9.2425
```

With `xi=0`, the total variance is the integral of the deterministic variance
path. If `v0 == theta` as well, the pricer reduces to Black–Scholes with
constant volatility `sqrt(v0)`.

## Heston Greeks, calibration and hedging

Start with [Heston pricing](notebooks/Heston_pricing.ipynb) for pricing examples.
Run [Heston verification](notebooks/Heston_verification.ipynb) to compare
fixed-variance delta with the minimum-variance stock hedge, fit synthetic
option quotes and measure hedge errors with and without costs. The last
section expects the sibling `Market_sumilator` checkout. Run
`python -m demo.app` for interactive Heston prices and sensitivities.

`heston_greeks` accepts the pricing arguments before expiry and returns
delta, gamma and sensitivity per unit of current variance. The stock-only
hedge in shares is `delta + rho * xi * variance_sensitivity / S0`.

`heston_call_batch` evaluates dividend-free European calls at a common strike and expiry across a vector of spots and current variances. It returns arrays of prices, deltas and variance sensitivities, and supports `delta_only=True` for hedging simulations.

`heston_calibration(quotes, S0=100, r=.03, weighting="price")` accepts
at least five distinct strike–expiry pairs. Each row supplies `K`, `tau`,
`option_type` and `market_price`. Use `weighting="inverse_vega"` to scale
errors by observed Black–Scholes vega with a floor of `0.001 * S0`.
Check `success` and the price residuals across starting guesses before using
the fitted parameters.

## Development

```sh
python -m pip install -e ".[test]"
python -m pytest
```

The [notebooks](notebooks/) provide optional walkthroughs. Install the `notebooks` extra with `python -m pip install -e ".[notebooks]"` to run them.
