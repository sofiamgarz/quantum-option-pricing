import math

import numpy as np
import pytest

from qopt.classical import monte_carlo_call, monte_carlo_grid
from qopt.market import (
    Market,
    black_scholes_call,
    black_scholes_delta,
    call_payoff,
    discretise,
    discretised_price,
)

M = Market()


def test_black_scholes_textbook_value():
    # Hull's classic example: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76
    m = Market(spot=42, rate=0.10, volatility=0.20, maturity=0.5)
    assert black_scholes_call(m, 40) == pytest.approx(4.76, abs=0.005)


def test_put_call_parity():
    # C - P = S - K e^(-rT); P computed from the log-normal expectation directly
    strike = 105.0
    z = np.linspace(-12, 12, 400_001)
    s_t = np.exp(M.log_mean + M.log_sd * z)
    weight = np.exp(-(z**2) / 2) / math.sqrt(2 * math.pi) * (z[1] - z[0])
    put = M.discount * float(np.sum(np.maximum(strike - s_t, 0) * weight))
    call = black_scholes_call(M, strike)
    assert call - put == pytest.approx(M.spot - strike * M.discount, abs=1e-6)


def test_delta_matches_finite_difference():
    h = 1e-4
    up = black_scholes_call(Market(spot=M.spot + h), 105)
    down = black_scholes_call(Market(spot=M.spot - h), 105)
    assert black_scholes_delta(M, 105) == pytest.approx((up - down) / (2 * h), abs=1e-6)


def test_grid_is_a_probability_distribution():
    for qubits in (2, 5, 9):
        g = discretise(M, qubits)
        assert len(g.prices) == 2**qubits
        assert g.qubits == qubits
        assert g.probabilities.sum() == pytest.approx(1.0, abs=1e-12)
        assert (g.probabilities >= 0).all()


def test_discretised_price_converges_with_a_wide_grid():
    exact = black_scholes_call(M, 105)
    err = [abs(discretised_price(M, discretise(M, q, width=5.0), 105) - exact) for q in (4, 8, 12)]
    assert err[0] > err[1] > err[2]
    assert err[2] < 1e-3


def test_payoff():
    assert list(call_payoff(np.array([90.0, 105.0, 120.0]), 105)) == [0.0, 0.0, 15.0]


def test_monte_carlo_agrees_with_black_scholes():
    price, se = monte_carlo_call(M, 105, 400_000, np.random.default_rng(0))
    assert abs(price - black_scholes_call(M, 105)) < 4 * se


def test_grid_monte_carlo_is_unbiased():
    g = discretise(M, 4)
    pay = call_payoff(g.prices, 105) / call_payoff(g.prices, 105).max()
    est = monte_carlo_grid(g, pay, 400_000, np.random.default_rng(1))
    assert est == pytest.approx(float(g.probabilities @ pay), abs=3e-3)
