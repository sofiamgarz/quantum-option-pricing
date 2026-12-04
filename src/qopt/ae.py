"""Three ways to estimate the amplitude a = sin^2(theta).

All three use the same physical fact: after k Grover iterations the ancilla
reads 1 with probability sin^2((2k + 1) theta). One run of Q^k A costs 2k + 1
oracle calls (A once, then k times A and A^dagger inside Q).

1. Canonical QAE (Brassard, Hoyer, Mosca and Tapp, 2002). Quantum phase
   estimation on Q, whose eigenvalues are e^(+-2i theta). With m evaluation
   qubits (M = 2^m) the outcome y gives a = sin^2(pi y / M), with error
   O(1 / M) using O(M) oracle calls: the quadratic speed-up over Monte
   Carlo's O(1 / sqrt(N)). It needs controlled powers of Q and an inverse QFT,
   i.e. deep circuits.

2. Maximum-likelihood AE (Suzuki et al., 2020). No phase estimation: run
   Q^k A for k = 0, 1, 2, 4, ..., measure each a few hundred times, and pick
   the theta that maximises the likelihood of all the counts together.

3. Iterative QAE (Grinko, Gacon, Zoufal and Woerner, 2021). Keep a confidence
   interval for theta; at each round choose the largest k for which the
   interval, magnified (4k + 2) times, still fits in half a turn (so the
   measurement is unambiguous), measure, and shrink the interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta as beta_dist

from .oracle import CircuitSimulator, PricingProblem


@dataclass
class Estimate:
    a: float
    oracle_calls: int
    details: dict = field(default_factory=dict)


class Sampler:
    """Measures the ancilla of Q^k A |0> with a given number of shots.

    The exact probability of each circuit comes from simulating that circuit
    (see CircuitSimulator); the counts are then a binomial draw, which is
    exactly the distribution a noiseless simulator or device would produce.
    A noise model can be supplied as a function k -> probability instead.
    """

    def __init__(self, problem: PricingProblem, rng: np.random.Generator, probability=None):
        self.problem = problem
        self.rng = rng
        self.calls = 0
        self._probability = probability or CircuitSimulator(problem).probability

    def probability(self, k: int) -> float:
        return self._probability(k)

    def measure(self, k: int, shots: int) -> int:
        self.calls += shots * (2 * k + 1)
        return int(self.rng.binomial(shots, min(1.0, max(0.0, self.probability(k)))))


# --- 1. canonical QAE ------------------------------------------------------------------------


def qae_distribution(theta: float, evaluation_qubits: int) -> np.ndarray:
    """Exact outcome distribution of canonical QAE for amplitude angle theta.

    A|0> splits evenly over the two eigenvectors of Q with phases +-theta/pi
    (in turns), so P(y) is the average of two Fejer kernels centred on them.
    """
    big_m = 2**evaluation_qubits
    y = np.arange(big_m)
    out = np.zeros(big_m)
    for omega in (theta / np.pi, 1 - theta / np.pi):
        d = omega - y / big_m
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.sin(big_m * np.pi * d) ** 2 / (big_m**2 * np.sin(np.pi * d) ** 2)
        f[np.isclose(np.sin(np.pi * d), 0)] = 1.0
        out += 0.5 * f
    return out / out.sum()


def canonical_qae(
    problem: PricingProblem,
    evaluation_qubits: int,
    shots: int,
    rng: np.random.Generator,
) -> Estimate:
    """Sample the exact QAE distribution and return the most frequent outcome's estimate."""
    big_m = 2**evaluation_qubits
    probs = qae_distribution(problem.theta, evaluation_qubits)
    counts = rng.multinomial(shots, probs)
    y = int(np.argmax(counts))
    # Each shot applies controlled-Q^(2^j) for j < m: M - 1 Grover iterations, each
    # calling A twice, plus the initial A: 2M - 1 oracle calls (same unit as Sampler).
    return Estimate(float(np.sin(np.pi * y / big_m) ** 2), shots * (2 * big_m - 1), {"y": y})


def canonical_qae_circuit(problem: PricingProblem, evaluation_qubits: int):
    """The real phase-estimation circuit (for validation at small sizes)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.library import QFTGate

    from .oracle import a_operator, grover_operator

    n = problem.qubits
    ev = QuantumRegister(evaluation_qubits, "eval")
    st = QuantumRegister(n + 1, "state")
    c = ClassicalRegister(evaluation_qubits, "y")
    qc = QuantumCircuit(ev, st, c)
    qc.compose(a_operator(problem), st, inplace=True)
    qc.h(ev)
    cq = grover_operator(problem).to_gate(label="Q").control(1)
    for j in range(evaluation_qubits):
        for _ in range(2**j):
            qc.append(cq, [ev[j], *st])
    qc.append(QFTGate(evaluation_qubits).inverse(), ev)
    qc.measure(ev, c)
    return qc


# --- 2. maximum-likelihood AE ------------------------------------------------------------------


DECAY_GRID = np.concatenate([[0.0], np.logspace(-4, 0, 60)])


def mlae(
    problem: PricingProblem,
    powers: int,
    shots: int,
    rng: np.random.Generator,
    sampler: Sampler | None = None,
    noise_aware: bool = False,
) -> Estimate:
    """Exponential schedule k = 0, 1, 2, 4, ..., 2^(powers-2); likelihood maximised over theta.

    With noise_aware=True the model also has a decay rate lambda,

        P_k = 1/2 + (sin^2((2k + 1) theta) - 1/2) * exp(-lambda (2k + 1)),

    which is what depolarising noise does to the ancilla, and the likelihood is
    maximised over (theta, lambda) together. lambda = 0 recovers plain MLAE.
    """
    s = sampler or Sampler(problem, rng)
    schedule = [0] + [2**j for j in range(powers - 1)]
    hits = [s.measure(k, shots) for k in schedule]

    ks = np.array(schedule)[:, None, None]
    h = np.array(hits)[:, None, None]
    decays = DECAY_GRID if noise_aware else np.array([0.0])

    def nll(theta, decay):
        """Negative log-likelihood of all counts on a (theta, decay) grid."""
        theta = np.atleast_1d(theta)[None, :, None]
        decay = np.atleast_1d(decay)[None, None, :]
        ideal = np.sin((2 * ks + 1) * theta) ** 2
        p = 0.5 + (ideal - 0.5) * np.exp(-decay * (2 * ks + 1))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(h * np.log(p) + (shots - h) * np.log(1 - p)).sum(axis=0)

    # The likelihood has many local minima (one per oscillation of the largest k),
    # so a fine grid finds the right basin and a bounded 1-D search polishes it.
    grid = np.linspace(0, np.pi / 2, 20 * 2 ** max(powers, 1) + 1)
    i, j = np.unravel_index(int(np.argmin(nll(grid, decays))), (len(grid), len(decays)))
    best, decay = grid[i], decays[j]
    step = grid[1] - grid[0]
    res = minimize_scalar(
        lambda t: float(nll(t, decay)[0, 0]),
        bounds=(max(0, best - step), min(np.pi / 2, best + step)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    details = {"schedule": schedule, "hits": hits, "decay": float(decay)}
    return Estimate(float(np.sin(res.x) ** 2), s.calls, details)


# --- 3. iterative QAE ------------------------------------------------------------------------


def _clopper_pearson(hits: int, n: int, alpha: float) -> tuple[float, float]:
    lo = 0.0 if hits == 0 else beta_dist.ppf(alpha / 2, hits, n - hits + 1)
    hi = 1.0 if hits == n else beta_dist.ppf(1 - alpha / 2, hits + 1, n - hits)
    return float(lo), float(hi)


def _find_next_k(k: int, theta_l: float, theta_u: float, up: bool, ratio: float = 2.0):
    """Largest K = 4k' + 2 >= ratio * (4k + 2) whose magnified interval stays in one half-turn."""
    big_k_i = 4 * k + 2
    big_k_max = int(1 / (2 * (theta_u - theta_l)))
    big_k = big_k_max - (big_k_max - 2) % 4
    while big_k >= ratio * big_k_i:
        lo, hi = (big_k * theta_l) % 1, (big_k * theta_u) % 1
        if hi <= 0.5 and lo <= 0.5 and lo <= hi:
            return (big_k - 2) // 4, True
        if hi >= 0.5 and lo >= 0.5 and lo <= hi:
            return (big_k - 2) // 4, False
        big_k -= 4
    return k, up


def iqae(
    problem: PricingProblem,
    epsilon: float,
    alpha: float = 0.05,
    shots: int = 100,
    rng: np.random.Generator | None = None,
    sampler: Sampler | None = None,
) -> Estimate:
    """Iterative QAE with Clopper-Pearson intervals.

    theta is measured in turns here: a = sin^2(2 pi theta).
    """
    s = sampler or Sampler(problem, rng or np.random.default_rng())
    rounds = math.ceil(math.log2(math.pi / (8 * epsilon)))
    theta_l, theta_u = 0.0, 0.25
    k, up = 0, True
    totals: dict[int, list[int]] = {}
    steps = 0
    while theta_u - theta_l > epsilon / math.pi and steps < 200:
        steps += 1
        k, up = _find_next_k(k, theta_l, theta_u, up)
        big_k = 4 * k + 2
        h = s.measure(k, shots)
        hits_n = totals.setdefault(k, [0, 0])
        hits_n[0] += h
        hits_n[1] += shots
        a_lo, a_hi = _clopper_pearson(hits_n[0], hits_n[1], alpha / rounds)
        acos_lo = math.acos(1 - 2 * a_lo) / (2 * math.pi)
        acos_hi = math.acos(1 - 2 * a_hi) / (2 * math.pi)
        if up:
            t_min, t_max = acos_lo, acos_hi
        else:
            t_min, t_max = 1 - acos_hi, 1 - acos_lo
        new_l = (math.floor(big_k * theta_l) + t_min) / big_k
        new_u = (math.floor(big_k * theta_u) + t_max) / big_k
        theta_l, theta_u = new_l, new_u  # as in Algorithm 1 of the paper: replace, not intersect
    theta = (theta_l + theta_u) / 2
    a_interval = (
        math.sin(2 * math.pi * theta_l) ** 2,
        math.sin(2 * math.pi * theta_u) ** 2,
    )
    return Estimate(
        math.sin(2 * math.pi * theta) ** 2,
        s.calls,
        {"interval": a_interval, "rounds": steps},
    )
