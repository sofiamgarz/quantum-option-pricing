# quantum-option-pricing

**Pricing a European call option with quantum amplitude estimation: three estimators built from the circuit up, benchmarked against Monte Carlo, with an honest look at noise and at what a real quantum advantage would take.**

Monte Carlo is how banks price most derivatives: simulate the market many times and average the payoff. Its error falls as 1/√N, so each extra correct digit costs 100 times more samples. Amplitude estimation (Brassard, Høyer, Mosca and Tapp, 2002) promises 1/N: in principle the same accuracy with the *square root* of the work. This repository builds that pipeline and measures whether the promise holds:

| Part | Question | Result |
|---|---|---|
| [1. The encoding](#1-turning-a-price-into-a-probability) | How does a qubit hold an option price? | A circuit whose ancilla reads 1 with probability exactly E[payoff] / max payoff (tested to 10<sup>−12</sup>). |
| [2. Grover's operator](#2-grovers-operator-the-engine) | Where does the speed-up come from? | The same sin²((2k+1)θ) oscillation as Grover search, verified on both. |
| [3. Three estimators](#3-three-ways-to-read-the-amplitude) | How do you read the amplitude out? | Canonical QAE, maximum-likelihood AE (MLAE) and iterative AE (IQAE) all reach the 1/N rate, with fitted slopes of −1.00 to −1.06 against −0.50 for Monte Carlo. |
| [4. The price](#4-pricing-across-strikes) | Does it price the option? | IQAE matches Black-Scholes within 6 cents across strikes 60–150, using about 52,000 oracle calls per price. |
| [5. Noise](#5-what-noise-does) | Does it survive real hardware? | At a 0.3% two-qubit error rate, deep circuits make plain MLAE *worse* (median error 6.45, against 0.016 without noise). Fitting the noise brings that down to 0.08. |
| [6. Advantage?](#6-is-there-a-quantum-advantage) | When would this beat a classical computer? | Not before fault-tolerant machines: published estimates need 4.7k–8k logical qubits. |

```bash
pip install -e '.[dev]'
qopt price --strike 105 --method iqae --epsilon 1e-3   # one price, with a 95% interval
qopt grover --qubits 5 --marked 19                     # Grover search, iteration by iteration
qopt experiments                                       # rerun everything into results/
qopt figures                                           # redraw every chart below
```

```text
$ qopt price --strike 105 --seed 1
Black-Scholes price            9.1218
price on the 32-point grid     9.1005
iqae estimate                  9.1035   (41,900 oracle calls)
95% interval                [9.0785, 9.1286]
```

The market throughout is S<sub>0</sub> = 100, r = 3%, σ = 25%, T = 1 year. Results are exact simulations of the Qiskit circuits, and noisy results are density-matrix simulations with Qiskit Aer. All randomness is seeded.

---

## 1. Turning a price into a probability

Under the risk-neutral measure the price of a payoff f is V = e<sup>−rT</sup> E[f(S<sub>T</sub>)], with S<sub>T</sub> log-normal. A quantum computer cannot hold a continuous distribution, so S<sub>T</sub> goes on a grid of 2<sup>n</sup> points with probabilities p<sub>i</sub>. The operator A then acts on n "price" qubits plus one ancilla:

A |0⟩<sub>n</sub>|0⟩ = Σ<sub>i</sub> √p<sub>i</sub> |i⟩ ( √(1 − f<sub>i</sub>) |0⟩ + √f<sub>i</sub> |1⟩ )

1. **State preparation** loads the amplitudes √p<sub>i</sub>.
2. **A uniformly controlled R<sub>y</sub>** writes the normalised payoff f<sub>i</sub> = max(x<sub>i</sub> − K, 0) / max payoff into the ancilla, with one rotation angle 2 arcsin √f<sub>i</sub> per grid point.

The ancilla reads 1 with probability a = Σ p<sub>i</sub> f<sub>i</sub>, so **price = e<sup>−rT</sup> · max payoff · a**. One application of A is one **oracle call**, the quantum counterpart of one Monte Carlo sample. Every cost below is counted in oracle calls.

The grid adds its own error, separate from estimation, which no quantum algorithm removes:

![Discretisation error](docs/figures/discretisation.svg)

*With the grid spanning ±3 standard deviations, the price stalls 2 cents off: the clipped tail is missing. A ±5 sd grid keeps improving and reaches 2.5×10<sup>−6</sup> at 12 qubits. A narrow grid is better for very few qubits and a wide one for many, so grid width is a real design choice.*

## 2. Grover's operator, the engine

Q = −A S<sub>0</sub> A<sup>†</sup> S<sub>χ</sub>, where S<sub>χ</sub> flips the sign of "good" states (ancilla = 1) and S<sub>0</sub> flips |0…0⟩. With a = sin²θ, each application of Q rotates the state by 2θ, so after k iterations

P(ancilla = 1) = sin²((2k + 1)θ).

This is exactly **Grover's search algorithm** (Grover, 1996). Search is the special case where A is the uniform superposition and the payoff is 1 on marked items and 0 elsewhere. The repository implements both from the gates up: phase oracle and diffuser for search, and the pricing circuit above.

![Grover oscillations](docs/figures/grover.svg)

*Left: searching for 1 item among 32, where 4 iterations find it with probability 0.999 (guessing one item at a time takes 16.5 tries on average). Right: the option-pricing circuit. In both, every circuit simulation lands on the curve to 10<sup>−10</sup>.*

Grover search runs Q a fixed number of times to *find* something. Amplitude estimation reads θ off the oscillation to *measure* something. When the "something" is the number of marked items, this is **quantum counting** (Brassard, Høyer and Tapp, 1998), also included (`grover.count_marked`). One detail matters: the minus sign in Q is a global phase. It is invisible in Grover search, but it matters once Q is *controlled*, as in phase estimation, so the circuit adds it back explicitly.

## 3. Three ways to read the amplitude

| Estimator | How it works | Circuit | Guarantee |
|---|---|---|---|
| **Canonical QAE** (Brassard et al., 2002) | Quantum phase estimation on Q. With m evaluation qubits (M = 2<sup>m</sup>), outcome y gives a = sin²(πy/M). | Controlled Q<sup>2<sup>j</sup></sup> and an inverse QFT: deepest | Error O(1/M) with probability ≥ 8/π² (Theorem 12) |
| **MLAE** (Suzuki et al., 2020) | Run Q<sup>k</sup>A for k = 0, 1, 2, 4, … and fit θ by maximum likelihood to all the counts together. | Q<sup>k</sup>A only: no phase estimation, no extra qubits | A maximum-likelihood fit; no interval by default |
| **IQAE** (Grinko et al., 2021) | Keep a confidence interval for θ. Each round, pick the largest k that keeps the measurement unambiguous, measure, and shrink the interval. | Q<sup>k</sup>A only | Error ε with confidence 1 − α (Clopper-Pearson) |

The phase-estimation circuit was simulated directly to check the theory behind canonical QAE:

![Canonical QAE histogram](docs/figures/qae_histogram.svg)

*5 evaluation qubits, 3 grid qubits, 20,000 shots. The total-variation distance between circuit and formula is 0.011. The two peaks are the eigenphases ±θ of Q, and both give the same estimate.*

Then all three estimators were compared against Monte Carlo on the same discretised distribution. Errors are averaged over 21 strikes (90 to 110) with 10 runs each, so no single lucky strike sets the curve:

![Convergence](docs/figures/convergence.svg)

| Fitted slope of log(error) vs log(calls) | Monte Carlo | Canonical QAE | MLAE | IQAE |
|---|---|---|---|---|
| median error | −0.50 | −1.06 | −1.02 | −1.01 |
| 95th-percentile error | −0.50 | −1.00 | −0.99 | −1.03 |
| root-mean-square error | −0.50 | −1.00 | −1.00 | −1.01 |
| oracle calls for a 1-cent median error | ≈ 1.4 million (extrapolated) | not reached in range | ≈ 39,000 | ≈ 32,000 |

All three quantum estimators show the full quadratic speed-up, and at one-cent accuracy they need 35 to 45 times fewer oracle calls than Monte Carlo. Three observations along the way:
- **Canonical QAE is held back by its grid.** It can only output sin²(πy/M), so with enough shots its error is a fixed offset set by how far the true a is from the nearest grid value. That offset is why it zigzags. With one shot per estimate it also has heavy tails, since the Fejér kernel decays only as 1/d², so the most frequent outcome of 10 shots is used.
- **MLAE and IQAE need no phase estimation.** They only need Q<sup>k</sup>A and a single measured qubit, which is why they are the variants considered for near-term hardware.
- **A bug the benchmark caught.** In my first IQAE version, each new confidence interval was intersected with the previous one. When an earlier interval had already missed (allowed with probability α), this produced empty intervals and errors many times ε. The root-mean-square error curve made it obvious. Replacing the interval, as in Algorithm 1 of the paper, fixed it. The tests now check the interval's coverage.

## 4. Pricing across strikes

![Price vs strike](docs/figures/price_vs_strike.svg)

*IQAE with ε = 10<sup>−3</sup> on a 5-qubit grid prices every strike from 60 to 150 within 6 cents of Black-Scholes, with about 52,000 oracle calls per price. The 95% interval contains the grid price, the number the circuit actually encodes, for all 19 strikes. Errors against Black-Scholes combine the grid's own offset (grey, up to 3.4 cents) with estimator noise. Deep in-the-money options have the widest intervals: the price scale (max payoff) multiplies the error in a.*

## 5. What noise does

The speed-up needs large k. Each Grover iteration is real circuitry, here after compiling to CX + single-qubit gates:

| Grid qubits | Qubits | CX in A | CX per Grover iteration Q | Depth of Q |
|---|---|---|---|---|
| 2 | 3 | 5 | 16 | 56 |
| 3 | 4 | 12 | 38 | 130 |
| 4 | 5 | 27 | 90 | 322 |
| 5 | 6 | 58 | 198 | 641 |
| 6 | 7 | 121 | 364 | 1,249 |
| 7 | 8 | 248 | 666 | 2,436 |

Q contains A twice (A and A<sup>†</sup>) plus a multi-controlled flip, and its cost roughly doubles with each grid qubit. With 3 grid qubits, each two-qubit gate was given a depolarising error p (and each single-qubit gate p/10). Every circuit was then simulated exactly as a density matrix:

![Noise](docs/figures/noise.svg)

*Left: noise damps the oscillation towards 1/2; at p = 1% the information is gone after 10 iterations. Right: plain MLAE (solid) assumes no noise. As soon as p ≥ 10<sup>−3</sup>, deeper circuits make its estimate worse, not better. Noise-aware MLAE (dashed) fits P<sub>k</sub> = ½ + (sin²((2k+1)θ) − ½)·e<sup>−λ(2k+1)</sup>, adding one decay rate λ. It recovers the downward trend up to p = 0.3%.*

| Median price error, deepest k = 16 | p = 0 | 10<sup>−4</sup> | 10<sup>−3</sup> | 3×10<sup>−3</sup> | 10<sup>−2</sup> |
|---|---|---|---|---|---|
| MLAE (assumes no noise) | 0.016 | 0.042 | 0.216 | 6.45 | 41.9 |
| noise-aware MLAE | 0.017 | 0.018 | 0.030 | 0.081 | 0.674 |

Modelling the noise has a price when there is none: the extra parameter raises the error by up to 1.2× at some depths without noise. When there is noise, it saves the estimate. It still cannot create information the noise destroyed: at p = 1% its error stays around 0.7 at every depth, because deeper circuits no longer add anything. This matches the 2026 trapped-ion experiment by Lal et al., where every noisy backend "saturates at an error floor of (2-5)x 10^{-2}". They recommend a shallow schedule "chosen so that the deepest circuit lands near p~1/2".

## 6. Is there a quantum advantage?

The fair answer is **not yet, and not on near-term hardware**.

- **Oracle calls are not seconds.** A classical sample of this payoff takes nanoseconds on a CPU. One Grover iteration here is 198 two-qubit gates for a 32-point grid, before error correction multiplies every gate into many physical operations.
- **The published thresholds assume fault tolerance.** Chakrabarti et al. (2021) costed realistic derivatives, an autocallable and a TARF, and found that the autocallable needs "8k logical qubits and a T-depth of 54 million". Quantum advantage would mean running that "at the order of a second", i.e. T-gates at 10 MHz. With quantum signal processing, Stamatopoulos and Zeng (2024) brought this down to "4.7k logical qubits, and quantum devices that can execute 10^9 T-gates at a rate of 45MHz". Their improvement is measured against a newer re-estimate of the same method, not directly against the 10 MHz figure.
- **Hardware demonstrations so far are small.** Stamatopoulos et al. (2020) ran option-pricing circuits on IBM Q Tokyo with error mitigation. Lal et al. (2026) ran MLAE on IonQ Forte-1, where the noiseless ε ∝ N<sup>−0.88</sup> scaling "does not survive on hardware".

The 1/N curve in part 3 is real, but it only pays off once error-corrected machines exist. Until then, the most useful thing to study is which estimators and noise models keep as much of the advantage as possible, which is what part 5 does.

---

## Code

```
src/qopt/
  market.py       Black-Scholes, log-normal grid, discretised price
  classical.py    Monte Carlo (exact log-normal and on the grid)
  oracle.py       A, Grover operator Q, exact simulator of Q^k A for any k
  ae.py           canonical QAE, MLAE (plain and noise-aware), IQAE
  grover.py       Grover search circuits, optimal iterations, quantum counting
  noise.py        compiled gate counts, Aer density-matrix noise
  experiments.py  every experiment behind the figures (writes results/*.csv)
  figures.py      every chart (reads results/, writes docs/figures/*.svg)
  cli.py          the qopt command
tests/            28 tests: finance identities, circuit vs formula, estimator accuracy, IQAE coverage
```

**How the simulation stays exact and fast.** The ancilla probability after Q<sup>k</sup>A is not computed from the sin² formula, which would assume the result being tested. The statevector A|0⟩ and the unitary of the Grover *circuit* are extracted from Qiskit once. Q is unitary, so its complex Schur form is diagonal, Q = Z diag(λ) Z<sup>†</sup>, and Q<sup>k</sup>A|0⟩ costs the same for k = 3 as for k = 3,000. The tests check it against step-by-step circuit simulation and against the formula. Measurement counts are binomial draws from these exact probabilities, which is the distribution a noiseless device would produce.

## Limitations

- **European calls on one asset.** These have a closed form, which is the point here: every estimate can be checked. Path-dependent and multi-asset payoffs are where Monte Carlo is actually needed. They also make A far more expensive, since it then needs arithmetic for the payoff.
- **Small grids.** 5 grid qubits (32 points) for the convergence study, and 3 for the density-matrix noise study.
- **Depolarising noise only.** It is a uniform, simple model. Real devices have coherent errors, crosstalk and readout error, which bias differently.
- **Oracle calls versus wall-clock time.** Calls are the standard currency for this comparison, but they hide the very different cost of one call on each platform (see part 6).

## References

- G. Brassard, P. Høyer, M. Mosca, A. Tapp, [*Quantum amplitude amplification and estimation*](https://arxiv.org/abs/quant-ph/0005055), in Quantum Computation and Information, Contemporary Mathematics 305, 53–74 (AMS, 2002).
- G. Brassard, P. Høyer, A. Tapp, [*Quantum counting*](https://arxiv.org/abs/quant-ph/9805082), ICALP 1998, LNCS 1443, 820–831.
- L. K. Grover, [*A fast quantum mechanical algorithm for database search*](https://arxiv.org/abs/quant-ph/9605043), STOC 1996, 212–219.
- A. Montanaro, [*Quantum speedup of Monte Carlo methods*](https://arxiv.org/abs/1504.06987), Proc. R. Soc. A 471, 20150301 (2015).
- P. Rebentrost, B. Gupt, T. R. Bromley, [*Quantum computational finance: Monte Carlo pricing of financial derivatives*](https://arxiv.org/abs/1805.00109), Phys. Rev. A 98, 022321 (2018).
- S. Woerner, D. J. Egger, [*Quantum risk analysis*](https://arxiv.org/abs/1806.06893), npj Quantum Inf. 5, 15 (2019).
- N. Stamatopoulos, D. J. Egger, Y. Sun, C. Zoufal, R. Iten, N. Shen, S. Woerner, [*Option pricing using quantum computers*](https://arxiv.org/abs/1905.02666), Quantum 4, 291 (2020).
- Y. Suzuki, S. Uno, R. Raymond, T. Tanaka, T. Onodera, N. Yamamoto, [*Amplitude estimation without phase estimation*](https://arxiv.org/abs/1904.10246), Quantum Inf. Process. 19, 75 (2020).
- D. Grinko, J. Gacon, C. Zoufal, S. Woerner, [*Iterative quantum amplitude estimation*](https://arxiv.org/abs/1912.05559), npj Quantum Inf. 7, 52 (2021).
- S. Chakrabarti, R. Krishnakumar, G. Mazzola, N. Stamatopoulos, S. Woerner, W. J. Zeng, [*A threshold for quantum advantage in derivative pricing*](https://arxiv.org/abs/2012.03819), Quantum 5, 463 (2021).
- S. Herbert, [*Quantum Monte Carlo integration: the full advantage in minimal circuit depth*](https://arxiv.org/abs/2105.09100), Quantum 6, 823 (2022).
- N. Stamatopoulos, W. J. Zeng, [*Derivative pricing using quantum signal processing*](https://arxiv.org/abs/2307.14310), Quantum 8, 1322 (2024).
- A. Lal, A. Khan, R. Lineswala, A. Chopra, [*Maximum-likelihood amplitude estimation for quantum Monte Carlo integration on trapped-ion hardware*](https://arxiv.org/abs/2609.25992), arXiv:2609.25992 (2026).
- F. Black, M. Scholes, [*The pricing of options and corporate liabilities*](https://doi.org/10.1086/260062), J. Political Economy 81(3), 637–654 (1973).

Related: classical pricing in [lob-options-pricer](https://github.com/sofiamgarz/lob-options-pricer) and [sde-financial-pde-solver](https://github.com/sofiamgarz/sde-financial-pde-solver); quantum cryptography in [post-quantum-lab](https://github.com/sofiamgarz/post-quantum-lab) and [qkd-lab](https://github.com/sofiamgarz/qkd-lab).

MIT licence.
