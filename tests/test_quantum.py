import numpy as np
import pytest

from qopt import grover
from qopt.ae import Sampler, canonical_qae, iqae, mlae, qae_distribution
from qopt.market import Market, discretise, discretised_price
from qopt.noise import noisy_probabilities, resources
from qopt.oracle import CircuitSimulator, call_problem, good_probability

M = Market()


@pytest.fixture(scope="module")
def problem():
    return call_problem(M, discretise(M, 3), 105.0)


def test_a_operator_encodes_the_discretised_price(problem):
    a = good_probability(problem, 0)
    assert a == pytest.approx(problem.amplitude, abs=1e-12)
    assert problem.price(a) == pytest.approx(discretised_price(M, problem.grid, 105.0), abs=1e-10)


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5, 8])
def test_grover_iterations_follow_sin_squared(problem, k):
    expected = np.sin((2 * k + 1) * problem.theta) ** 2
    assert good_probability(problem, k) == pytest.approx(expected, abs=1e-10)


def test_fast_simulator_matches_the_circuit(problem):
    sim = CircuitSimulator(problem)
    for k in (0, 1, 4, 9):
        assert sim.probability(k) == pytest.approx(good_probability(problem, k), abs=1e-10)
    # and the closed form at a depth the circuit simulation would be slow for
    k = 2000
    assert sim.probability(k) == pytest.approx(np.sin((2 * k + 1) * problem.theta) ** 2, abs=1e-8)


def test_qae_distribution_is_normalised_and_peaks_near_the_answer(problem):
    for m in (3, 6, 9):
        d = qae_distribution(problem.theta, m)
        assert d.sum() == pytest.approx(1.0)
        y = int(np.argmax(d))
        assert abs(np.sin(np.pi * y / 2**m) ** 2 - problem.amplitude) < 4 / 2**m


def test_canonical_qae_circuit_matches_theory(problem):
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    from qopt.ae import canonical_qae_circuit

    m = 4
    sim = AerSimulator(seed_simulator=1)
    qc = canonical_qae_circuit(problem, m)
    counts = sim.run(transpile(qc, sim), shots=20000).result().get_counts()
    sampled = np.array([counts.get(format(y, f"0{m}b"), 0) for y in range(2**m)]) / 20000
    tvd = 0.5 * np.abs(sampled - qae_distribution(problem.theta, m)).sum()
    assert tvd < 0.03


def test_estimators_converge(problem):
    rng = np.random.default_rng(5)
    a = problem.amplitude
    assert abs(canonical_qae(problem, 9, 10, rng).a - a) < 0.01
    assert abs(mlae(problem, 8, 100, rng).a - a) < 2e-3
    e = iqae(problem, 1e-4, 0.05, 100, rng)
    lo, hi = e.details["interval"]
    assert lo - 1e-9 <= a <= hi + 1e-9
    assert abs(e.a - a) < 2e-4


def test_oracle_calls_are_counted(problem):
    s = Sampler(problem, np.random.default_rng(0))
    s.measure(0, 10)
    s.measure(3, 10)
    assert s.calls == 10 * 1 + 10 * 7


def test_iqae_interval_covers_truth_at_the_stated_rate(problem):
    rng = np.random.default_rng(9)
    sim = CircuitSimulator(problem)
    a = problem.amplitude
    covered = 0
    for _ in range(100):
        e = iqae(problem, 1e-3, 0.05, 100, sampler=Sampler(problem, rng, sim.probability))
        lo, hi = e.details["interval"]
        covered += lo - 1e-12 <= a <= hi + 1e-12
    assert covered >= 90  # nominal 95%; Clopper-Pearson with a union bound is conservative


def test_noise_drives_the_ancilla_to_one_half(problem):
    ideal = noisy_probabilities(problem, [0, 8], 0.0)
    assert ideal[8] == pytest.approx(np.sin(17 * problem.theta) ** 2, abs=1e-8)
    noisy = noisy_probabilities(problem, [32], 0.02)
    assert noisy[32] == pytest.approx(0.5, abs=0.02)


def test_resources_grow_with_grid_size():
    small = resources(call_problem(M, discretise(M, 2), 105.0))
    big = resources(call_problem(M, discretise(M, 4), 105.0))
    assert 0 < small["q_cx"] < big["q_cx"]


@pytest.mark.parametrize(("n", "marked"), [(4, [6]), (5, [3, 17]), (6, [0, 9, 33, 60])])
def test_grover_search_matches_formula(n, marked):
    for k in range(6):
        assert grover.success_probability(n, marked, k) == pytest.approx(
            grover.predicted_success(n, len(marked), k), abs=1e-10
        )


def test_optimal_iterations_succeed_with_high_probability():
    for n, m in ((5, 1), (8, 1), (8, 4)):
        k = grover.optimal_iterations(n, m)
        assert grover.predicted_success(n, m, k) > 0.95


def test_quantum_counting():
    rng = np.random.default_rng(2)
    assert grover.count_marked(6, 4, 9, 20, rng) == pytest.approx(4, abs=0.2)
