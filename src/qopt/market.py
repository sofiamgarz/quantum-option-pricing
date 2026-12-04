"""The finance side: Black-Scholes, the log-normal terminal price and its discretisation.

Under the risk-neutral measure the stock follows geometric Brownian motion,

    dS = r S dt + sigma S dW  =>  S_T = S_0 exp((r - sigma^2 / 2) T + sigma sqrt(T) Z),

with Z ~ N(0, 1), and the price of a payoff f(S_T) is its discounted expectation,

    V = e^(-rT) E[f(S_T)].

For a European call f(S) = max(S - K, 0) this expectation has the closed form
of Black and Scholes (1973), which every estimator here is checked against.

A quantum computer cannot hold a continuous distribution, so S_T is put on a
grid of 2^n points and each point gets the probability mass of its bin. That
discretisation (and truncating the tails) is a *separate* source of error from
the estimation error that amplitude estimation is about; both are reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Market:
    spot: float = 100.0
    rate: float = 0.03
    volatility: float = 0.25
    maturity: float = 1.0  # years

    @property
    def log_mean(self) -> float:
        return math.log(self.spot) + (self.rate - 0.5 * self.volatility**2) * self.maturity

    @property
    def log_sd(self) -> float:
        return self.volatility * math.sqrt(self.maturity)

    @property
    def discount(self) -> float:
        return math.exp(-self.rate * self.maturity)


def black_scholes_call(m: Market, strike: float) -> float:
    d1 = (math.log(m.spot / strike) + (m.rate + 0.5 * m.volatility**2) * m.maturity) / m.log_sd
    d2 = d1 - m.log_sd
    return m.spot * norm.cdf(d1) - strike * m.discount * norm.cdf(d2)


def black_scholes_delta(m: Market, strike: float) -> float:
    d1 = (math.log(m.spot / strike) + (m.rate + 0.5 * m.volatility**2) * m.maturity) / m.log_sd
    return float(norm.cdf(d1))


@dataclass(frozen=True)
class Grid:
    """S_T on 2^n points with bin probabilities."""

    prices: np.ndarray
    probabilities: np.ndarray
    lower: float
    upper: float

    @property
    def qubits(self) -> int:
        return int(math.log2(len(self.prices)))


def discretise(m: Market, qubits: int, width: float = 3.0) -> Grid:
    """Grid over [exp(mu - w sd), exp(mu + w sd)]; each point gets its bin's log-normal mass.

    Mass outside the range is folded into the end bins, so probabilities sum to 1.
    """
    lo = math.exp(m.log_mean - width * m.log_sd)
    hi = math.exp(m.log_mean + width * m.log_sd)
    points = np.linspace(lo, hi, 2**qubits)
    step = points[1] - points[0]
    edges = np.concatenate([[0.0], points[:-1] + step / 2, [np.inf]])
    cdf = norm.cdf((np.log(np.maximum(edges, 1e-300)) - m.log_mean) / m.log_sd)
    cdf[0], cdf[-1] = 0.0, 1.0
    return Grid(points, np.diff(cdf), lo, hi)


def call_payoff(prices: np.ndarray, strike: float) -> np.ndarray:
    return np.maximum(prices - strike, 0.0)


def discretised_price(m: Market, grid: Grid, strike: float) -> float:
    """The exact value the quantum circuit encodes: e^(-rT) sum_i p_i max(x_i - K, 0)."""
    return m.discount * float(grid.probabilities @ call_payoff(grid.prices, strike))
