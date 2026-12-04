"""Grover search: where the Q operator comes from.

Search for M marked items among N = 2^n. Start in the uniform superposition,
whose overlap with the marked items is sin(theta) = sqrt(M / N). One Grover
iteration (phase oracle, then the "inversion about the mean" diffuser) rotates
the state by 2 theta towards the marked items, so after k iterations

    P(measure a marked item) = sin^2((2k + 1) theta).

The best k is about (pi / 4) sqrt(N / M): the quadratic speed-up over trying
items one by one. This is the same formula as for the option-pricing circuit:
Grover search is amplitude amplification with a uniform A and a 0/1 payoff.

Running phase estimation on the Grover operator instead of measuring after a
fixed k gives *quantum counting* (Brassard, Hoyer and Tapp, 1998): an estimate
of M itself. That is amplitude estimation again, `count_marked` below.
"""

from __future__ import annotations

import math

import numpy as np

from .ae import qae_distribution


def oracle(n: int, marked: list[int]):
    """Phase oracle: |x> -> -|x> for every marked x."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n, name="oracle")
    for x in marked:
        zeros = [q for q in range(n) if not (x >> q) & 1]
        if zeros:
            qc.x(zeros)
        qc.h(n - 1)
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)
        if zeros:
            qc.x(zeros)
    return qc


def diffuser(n: int):
    """Inversion about the mean, 2|s><s| - 1 with |s> the uniform superposition."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n, name="diffuser")
    qc.h(range(n))
    qc.x(range(n))
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    qc.x(range(n))
    qc.h(range(n))
    return qc


def search_circuit(n: int, marked: list[int], k: int):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    qc.h(range(n))
    o, d = oracle(n, marked), diffuser(n)
    for _ in range(k):
        qc.compose(o, inplace=True)
        qc.compose(d, inplace=True)
    return qc


def success_probability(n: int, marked: list[int], k: int) -> float:
    """P(marked) after k iterations, from a statevector simulation of the circuit."""
    from qiskit.quantum_info import Statevector

    probs = Statevector.from_instruction(search_circuit(n, marked, k)).probabilities()
    return float(probs[list(marked)].sum())


def theta(n: int, m: int) -> float:
    return math.asin(math.sqrt(m / 2**n))


def predicted_success(n: int, m: int, k: int) -> float:
    return math.sin((2 * k + 1) * theta(n, m)) ** 2


def optimal_iterations(n: int, m: int) -> int:
    """The k that brings the state closest to the marked subspace: round(pi / (4 theta) - 1/2)."""
    return max(0, round(math.pi / (4 * theta(n, m)) - 0.5))


def count_marked(
    n: int, m: int, evaluation_qubits: int, shots: int, rng: np.random.Generator
) -> float:
    """Quantum counting: estimate M from phase estimation on the Grover operator."""
    big_m = 2**evaluation_qubits
    counts = rng.multinomial(shots, qae_distribution(theta(n, m), evaluation_qubits))
    y = int(np.argmax(counts))
    return 2**n * math.sin(math.pi * y / big_m) ** 2
