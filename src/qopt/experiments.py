"""The experiments behind every figure and table in the README.

Each function writes one CSV under results/. All randomness is seeded.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import grover
from .ae import (
    Sampler,
    canonical_qae,
    canonical_qae_circuit,
    iqae,
    mlae,
    qae_distribution,
)
from .market import Market, black_scholes_call, discretise, discretised_price
from .noise import noisy_probability_function, resources
from .oracle import CircuitSimulator, call_problem

MARKET = Market()
QUBITS = 5  # 32 grid points for S_T, plus one ancilla
STRIKES = np.arange(90.0, 111.0)  # errors are averaged over 21 at-the-money-ish strikes
REPS = 10  # runs per strike and setting -> 210 runs per point


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _number(v: str):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _summary(method: str, setting, calls: list[int], errors: list[float]) -> dict:
    e = np.asarray(errors)
    return {
        "method": method,
        "setting": setting,
        "oracle_calls": float(np.mean(calls)),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "median_abs_error": float(np.median(np.abs(e))),
        "p95_abs_error": float(np.percentile(np.abs(e), 95)),
        "runs": len(e),
    }


def convergence(out: Path) -> Path:
    """Price error (in currency units) against oracle calls for the four estimators.

    Errors are measured against the discretised price, the number the circuit
    actually encodes, so only *estimation* error is counted here.
    """
    rng = np.random.default_rng(2026)
    problems = [call_problem(MARKET, discretise(MARKET, QUBITS), k) for k in STRIKES]
    sims = [CircuitSimulator(p) for p in problems]
    rows = []

    for n in np.unique(np.round(np.logspace(1, 6, 11)).astype(int)):
        errors, calls = [], []
        for p in problems:
            for _ in range(REPS):
                counts = rng.multinomial(n, p.grid.probabilities)
                errors.append(p.price(counts @ p.payoff / n - p.amplitude))
                calls.append(n)
        rows.append(_summary("Monte Carlo", int(n), calls, errors))

    for m in range(3, 12):
        errors, calls = [], []
        for p in problems:
            for _ in range(REPS):
                e = canonical_qae(p, m, shots=10, rng=rng)
                errors.append(p.price(e.a - p.amplitude))
                calls.append(e.oracle_calls)
        rows.append(_summary("canonical QAE", m, calls, errors))

    for powers in range(1, 11):
        errors, calls = [], []
        for p, sim in zip(problems, sims, strict=True):
            for _ in range(REPS):
                e = mlae(p, powers, 100, rng, sampler=Sampler(p, rng, sim.probability))
                errors.append(p.price(e.a - p.amplitude))
                calls.append(e.oracle_calls)
        rows.append(_summary("MLAE", powers, calls, errors))

    for eps in np.logspace(-1, -5.5, 10):
        errors, calls = [], []
        for p, sim in zip(problems, sims, strict=True):
            for _ in range(REPS):
                e = iqae(p, float(eps), 0.05, 100, sampler=Sampler(p, rng, sim.probability))
                errors.append(p.price(e.a - p.amplitude))
                calls.append(e.oracle_calls)
        rows.append(_summary("IQAE", float(eps), calls, errors))
    return write_csv(rows, out)


def fitted_slopes(
    rows: list[dict], statistic: str = "median_abs_error", min_calls: float = 1e3
) -> dict[str, float]:
    """Least-squares slope of log(error) against log(oracle calls), per method."""
    out = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        pts = [(r["oracle_calls"], r[statistic]) for r in rows if r["method"] == method]
        pts = [(c, e) for c, e in pts if c >= min_calls and e > 0]
        x, y = np.log10([c for c, _ in pts]), np.log10([e for _, e in pts])
        out[method] = float(np.polyfit(x, y, 1)[0])
    return out


def price_vs_strike(out: Path) -> Path:
    """Black-Scholes, the discretised price, and IQAE with its confidence interval."""
    rng = np.random.default_rng(7)
    grid = discretise(MARKET, QUBITS)
    rows = []
    for strike in np.arange(60.0, 151.0, 5.0):
        p = call_problem(MARKET, grid, strike)
        e = iqae(p, 1e-3, 0.05, 100, rng=rng)
        lo, hi = e.details["interval"]
        rows.append(
            {
                "strike": strike,
                "black_scholes": black_scholes_call(MARKET, strike),
                "discretised": discretised_price(MARKET, grid, strike),
                "iqae": p.price(e.a),
                "iqae_low": p.price(lo),
                "iqae_high": p.price(hi),
                "oracle_calls": e.oracle_calls,
            }
        )
    return write_csv(rows, out)


def discretisation(out: Path, strike: float = 105.0) -> Path:
    """|grid price - Black-Scholes| for several grid sizes and widths: error QAE cannot remove."""
    exact = black_scholes_call(MARKET, strike)
    rows = []
    for width in (3.0, 4.0, 5.0):
        for qubits in range(2, 13):
            price = discretised_price(MARKET, discretise(MARKET, qubits, width), strike)
            rows.append(
                {
                    "width_sd": width,
                    "qubits": qubits,
                    "price": price,
                    "abs_error": abs(price - exact),
                }
            )
    return write_csv(rows, out)


def circuit_resources(out: Path, strike: float = 105.0) -> Path:
    rows = []
    for qubits in range(2, 8):
        p = call_problem(MARKET, discretise(MARKET, qubits), strike)
        rows.append({"grid_qubits": qubits, **resources(p)})
    return write_csv(rows, out)


NOISE_RATES = [0.0, 1e-4, 1e-3, 3e-3, 1e-2]
NOISE_QUBITS = 3  # 8 grid points: small enough for exact density-matrix simulation


def noise(out_curves: Path, out_mlae: Path, strike: float = 105.0) -> tuple[Path, Path]:
    """Noisy P_k curves, and MLAE's price error as the schedule gets deeper."""
    rng = np.random.default_rng(11)
    p = call_problem(MARKET, discretise(MARKET, NOISE_QUBITS), strike)
    ks = list(range(0, 33))
    curves, mlae_rows = [], []
    for p2 in NOISE_RATES:
        prob = noisy_probability_function(p, ks, p2)
        curves += [{"cx_error": p2, "k": k, "p_good": prob(k)} for k in ks]
        for aware in (False, True):
            for powers in range(1, 7):  # deepest k = 2^(powers - 2), up to 16
                errors, calls = [], []
                for _ in range(200):
                    sampler = Sampler(p, rng, prob)
                    e = mlae(p, powers, 1000, rng, sampler=sampler, noise_aware=aware)
                    errors.append(p.price(e.a - p.amplitude))
                    calls.append(e.oracle_calls)
                row = _summary("noise-aware MLAE" if aware else "MLAE", powers, calls, errors)
                deepest = 2 ** (powers - 2) if powers > 1 else 0
                mlae_rows.append({"cx_error": p2, "deepest_k": deepest, **row})
    return write_csv(curves, out_curves), write_csv(mlae_rows, out_mlae)


def grover_oscillations(out: Path) -> Path:
    """Circuit-simulated success probabilities vs sin^2((2k+1) theta), for search and pricing."""
    rows = []
    for k in range(0, 13):
        rows.append(
            {
                "problem": "search: 1 of 32",
                "k": k,
                "circuit": grover.success_probability(5, [19], k),
                "formula": grover.predicted_success(5, 1, k),
            }
        )
    p = call_problem(MARKET, discretise(MARKET, QUBITS), 105.0)
    sim = CircuitSimulator(p)
    for k in range(0, 13):
        rows.append(
            {
                "problem": "call option, K = 105",
                "k": k,
                "circuit": sim.probability(k),
                "formula": float(np.sin((2 * k + 1) * p.theta) ** 2),
            }
        )
    return write_csv(rows, out)


def qae_histogram(out: Path, evaluation_qubits: int = 5, shots: int = 20000) -> Path:
    """The real phase-estimation circuit, sampled with Aer, against the exact distribution."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    p = call_problem(MARKET, discretise(MARKET, NOISE_QUBITS), 105.0)
    qc = canonical_qae_circuit(p, evaluation_qubits)
    sim = AerSimulator(seed_simulator=3)
    counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
    exact = qae_distribution(p.theta, evaluation_qubits)
    big_m = 2**evaluation_qubits
    rows = [
        {
            "y": y,
            "estimate_a": float(np.sin(np.pi * y / big_m) ** 2),
            "simulated": counts.get(format(y, f"0{evaluation_qubits}b"), 0) / shots,
            "exact": float(exact[y]),
            "true_a": p.amplitude,
        }
        for y in range(big_m)
    ]
    return write_csv(rows, out)


def run_all(results: Path) -> list[Path]:
    paths = [
        convergence(results / "convergence.csv"),
        price_vs_strike(results / "price_vs_strike.csv"),
        discretisation(results / "discretisation.csv"),
        circuit_resources(results / "resources.csv"),
        *noise(results / "noise_curves.csv", results / "noise_mlae.csv"),
        grover_oscillations(results / "grover.csv"),
        qae_histogram(results / "qae_histogram.csv"),
    ]
    for p in paths:
        print("wrote", p, flush=True)
    return paths
