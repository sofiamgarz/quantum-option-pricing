"""Classical Monte Carlo: the baseline amplitude estimation is supposed to beat.

Draw N samples of S_T, average the payoff, discount. The central limit theorem
gives an error of sd(f) / sqrt(N): to gain one more correct digit you need 100
times more samples. That N^(-1/2) rate is what amplitude estimation improves
to N^(-1), counted in calls to the "oracle" that produces one sample.
"""

from __future__ import annotations

import numpy as np

from .market import Grid, Market, call_payoff


def monte_carlo_call(
    m: Market, strike: float, samples: int, rng: np.random.Generator
) -> tuple[float, float]:
    """(price estimate, standard error) from exact log-normal sampling."""
    z = rng.standard_normal(samples)
    s_t = np.exp(m.log_mean + m.log_sd * z)
    pay = m.discount * call_payoff(s_t, strike)
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(samples))


def monte_carlo_grid(grid: Grid, payoff: np.ndarray, samples: int, rng) -> float:
    """Monte Carlo on the *same* discretised distribution the quantum circuit loads.

    Sampling grid points and averaging the normalised payoff is the classical
    analogue of measuring the circuit's ancilla qubit: this is the fair
    comparison for counting oracle calls.
    """
    idx = rng.choice(len(grid.prices), size=samples, p=grid.probabilities)
    return float(payoff[idx].mean())
