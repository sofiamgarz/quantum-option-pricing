"""What gate errors do to amplitude estimation.

The speed-up comes from running Q^k A with k large. On hardware without error
correction every extra Grover iteration adds a few dozen to a few hundred
two-qubit gates (see `resources`), each of which fails with some probability.
Under depolarising noise the ancilla's probability decays towards 1/2:

    P_k ~ 1/2 + (sin^2((2k + 1) theta) - 1/2) * exp(-lambda k)

so the information gained from large k vanishes. Here the circuits are
compiled to a CX + single-qubit basis and simulated exactly as density
matrices with Qiskit Aer, then MLAE (which assumes no noise) is run on the
noisy outcome probabilities to measure how far off it ends up.
"""

from __future__ import annotations

from functools import cache

from .oracle import PricingProblem, a_operator, grover_operator

BASIS = ["cx", "rz", "sx", "x"]


def compiled(problem: PricingProblem):
    """(A, Q) compiled to CX + rz/sx/x, so the gate counts are what a device would run."""
    from qiskit import transpile

    opts = {"basis_gates": BASIS, "optimization_level": 1, "seed_transpiler": 0}
    return transpile(a_operator(problem), **opts), transpile(grover_operator(problem), **opts)


def resources(problem: PricingProblem) -> dict:
    """CX count and depth of A and Q after compilation."""
    a, q = compiled(problem)
    return {
        "qubits": problem.qubits + 1,
        "a_cx": a.count_ops().get("cx", 0),
        "a_depth": a.depth(),
        "q_cx": q.count_ops().get("cx", 0),
        "q_depth": q.depth(),
    }


def depolarizing_model(p2: float):
    """Depolarising error p2 on every CX and p2 / 10 on every single-qubit gate."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    model = NoiseModel()
    if p2 > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
        model.add_all_qubit_quantum_error(depolarizing_error(p2 / 10, 1), ["sx", "x"])
    return model


def noisy_probabilities(problem: PricingProblem, ks: list[int], p2: float) -> dict[int, float]:
    """P(ancilla = 1) after Q^k A under depolarising noise, as exact density-matrix results."""
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    a, q = compiled(problem)
    sim = AerSimulator(method="density_matrix", noise_model=depolarizing_model(p2))
    out = {}
    for k in ks:
        qc = QuantumCircuit(problem.qubits + 1)
        qc.compose(a, inplace=True)
        for _ in range(k):
            qc.compose(q, inplace=True)
        qc.save_probabilities([problem.qubits])
        result = sim.run(qc, shots=None).result()
        out[k] = float(result.data()["probabilities"][1])
    return out


def noisy_probability_function(problem: PricingProblem, ks: list[int], p2: float):
    """A k -> P_k function for `ae.Sampler`, precomputed on the schedule ks."""
    table = noisy_probabilities(problem, ks, p2)

    @cache
    def p(k: int) -> float:
        return table[k]

    return p
