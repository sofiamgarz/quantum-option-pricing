"""Encoding the option price as the amplitude of a quantum state.

The operator A acts on n "price" qubits and one ancilla:

    A |0>_n |0> = sum_i sqrt(p_i) |i>_n ( sqrt(1 - f_i) |0> + sqrt(f_i) |1> )

1. State preparation loads the discretised distribution: amplitude sqrt(p_i)
   on grid point i.
2. A uniformly controlled Ry rotation (one angle per grid point,
   theta_i = 2 arcsin sqrt(f_i)) writes the normalised payoff
   f_i = max(x_i - K, 0) / max_payoff into the ancilla.

The probability of measuring the ancilla in |1> is then

    a = sum_i p_i f_i = E[payoff] / max_payoff

so the option price is e^(-rT) * max_payoff * a. One application of A is one
"oracle call": the quantum counterpart of drawing one Monte Carlo sample.

Grover's operator Q = A S_0 A^dagger S_chi (S_chi flips the sign of states
with ancilla |1>, S_0 flips |0...0>) rotates within the plane spanned by the
"good" and "bad" parts of A|0>. With a = sin^2(theta_a), each application
rotates by 2 theta_a, so

    P(ancilla = 1 after Q^k A |0>) = sin^2((2k + 1) theta_a).

This is exactly the amplitude amplification of Grover's search algorithm;
amplitude *estimation* reads theta_a off this oscillation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import Grid, Market, call_payoff


@dataclass(frozen=True)
class PricingProblem:
    grid: Grid
    payoff: np.ndarray  # normalised to [0, 1]
    scale: float  # discount * max payoff: price = scale * a

    @property
    def qubits(self) -> int:
        return self.grid.qubits

    @property
    def amplitude(self) -> float:
        """The exact a = sum p_i f_i the algorithms try to estimate."""
        return float(self.grid.probabilities @ self.payoff)

    @property
    def theta(self) -> float:
        return float(np.arcsin(np.sqrt(self.amplitude)))

    def price(self, a: float) -> float:
        return self.scale * a


def call_problem(m: Market, grid: Grid, strike: float) -> PricingProblem:
    pay = call_payoff(grid.prices, strike)
    top = float(pay.max())
    if top <= 0:
        raise ValueError("strike above the grid: the option is worthless on this grid")
    return PricingProblem(grid, pay / top, m.discount * top)


def a_operator(problem: PricingProblem):
    """The circuit A on n + 1 qubits (ancilla last)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, UCRYGate

    n = problem.qubits
    qc = QuantumCircuit(n + 1, name="A")
    qc.append(StatePreparation(np.sqrt(problem.grid.probabilities)), range(n))
    angles = list(2 * np.arcsin(np.sqrt(np.clip(problem.payoff, 0, 1))))
    qc.append(UCRYGate(angles), [n, *range(n)])  # target first, then controls
    return qc


def grover_operator(problem: PricingProblem):
    """Q = A S_0 A^dagger S_chi as a circuit on n + 1 qubits."""
    from qiskit import QuantumCircuit

    n = problem.qubits
    a = a_operator(problem)
    qc = QuantumCircuit(n + 1, name="Q")
    qc.z(n)  # S_chi: -1 on the good subspace (ancilla = 1)
    qc.compose(a.inverse(), inplace=True)
    # S_0: -1 on |0...0>, built as X^(n+1) . (multi-controlled Z) . X^(n+1)
    qc.x(range(n + 1))
    qc.h(n)
    qc.mcx(list(range(n)), n)
    qc.h(n)
    qc.x(range(n + 1))
    qc.compose(a, inplace=True)
    # A S_0 A^dagger S_chi equals -Q (Brassard et al. define Q = -A S_0 A^dagger S_chi).
    # The sign is invisible in measurement probabilities but matters once Q is *controlled*
    # (phase estimation), so it is restored as a global phase.
    qc.global_phase += np.pi
    return qc


def amplified_circuit(problem: PricingProblem, k: int):
    """A followed by k Grover iterations, ancilla measured into one classical bit."""
    from qiskit import ClassicalRegister, QuantumCircuit

    n = problem.qubits
    qc = QuantumCircuit(n + 1)
    qc.compose(a_operator(problem), inplace=True)
    q = grover_operator(problem)
    for _ in range(k):
        qc.compose(q, inplace=True)
    out = ClassicalRegister(1, "anc")
    qc.add_register(out)
    qc.measure(n, out[0])
    return qc


class CircuitSimulator:
    """Exact P(ancilla = 1) after Q^k A|0> for any k, from the circuits' own unitaries.

    The statevector A|0> and the 2^(n+1) x 2^(n+1) matrix of the Grover circuit
    are computed once from the Qiskit circuits. Q is unitary, so its complex
    Schur form is diagonal: Q = Z diag(lambda) Z^dagger. Then
    Q^k A|0> = Z diag(lambda^k) Z^dagger A|0>, which costs the same for k = 3
    as for k = 3000. Nothing here uses the closed form sin^2((2k + 1) theta);
    the tests check that the two agree.
    """

    def __init__(self, problem: PricingProblem):
        from qiskit.quantum_info import Operator, Statevector
        from scipy.linalg import schur

        n = problem.qubits
        psi0 = Statevector.from_instruction(a_operator(problem)).data
        t, z = schur(Operator(grover_operator(problem)).data, output="complex")
        self._eigenvalues = np.diag(t)
        self._z = z
        self._coefficients = z.conj().T @ psi0
        # Qiskit orders qubits little-endian: the ancilla (qubit n) is the top bit.
        self._good = ((np.arange(2 ** (n + 1)) >> n) & 1).astype(bool)

    def probability(self, k: int) -> float:
        psi = self._z @ (self._eigenvalues**k * self._coefficients)
        return float(np.sum(np.abs(psi[self._good]) ** 2))


def good_probability(problem: PricingProblem, k: int) -> float:
    """Exact P(ancilla = 1) after Q^k A|0>, from a statevector simulation of the circuit."""
    from qiskit.quantum_info import Statevector

    qc = amplified_circuit(problem, k).remove_final_measurements(inplace=False)
    return float(Statevector.from_instruction(qc).probabilities([problem.qubits])[1])
