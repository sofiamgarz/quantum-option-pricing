"""Command line: `qopt price`, `qopt grover`, `qopt experiments`, `qopt figures`."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _price(args) -> None:
    from .ae import canonical_qae, iqae, mlae
    from .market import Market, black_scholes_call, discretise, discretised_price
    from .oracle import call_problem

    m = Market(args.spot, args.rate, args.volatility, args.maturity)
    grid = discretise(m, args.qubits, args.width)
    p = call_problem(m, grid, args.strike)
    rng = np.random.default_rng(args.seed)
    if args.method == "canonical":
        e = canonical_qae(p, args.evaluation_qubits, args.shots, rng)
    elif args.method == "mlae":
        e = mlae(p, args.powers, args.shots, rng)
    else:
        e = iqae(p, args.epsilon, args.alpha, args.shots, rng)
    rows = [
        ("Black-Scholes price", black_scholes_call(m, args.strike), ""),
        (f"price on the {2**args.qubits}-point grid", discretised_price(m, grid, args.strike), ""),
        (f"{args.method} estimate", p.price(e.a), f"({e.oracle_calls:,} oracle calls)"),
    ]
    for label, value, note in rows:
        print(f"{label:<28}{value:9.4f}   {note}".rstrip())
    if "interval" in e.details:
        lo, hi = e.details["interval"]
        label = f"{100 * (1 - args.alpha):.0f}% interval"
        print(f"{label:<28}[{p.price(lo):.4f}, {p.price(hi):.4f}]")


def _grover(args) -> None:
    from . import grover

    marked = [int(x) for x in args.marked.split(",")]
    best = grover.optimal_iterations(args.qubits, len(marked))
    print(f"N = {2**args.qubits}, marked {marked}, best number of iterations {best}")
    for k in range(best + 3):
        p = grover.success_probability(args.qubits, marked, k)
        print(f"k = {k:2d}   P(marked) = {p:.4f}   {'#' * round(40 * p)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="qopt", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("price", help="price a European call with amplitude estimation")
    pr.add_argument("--strike", type=float, default=105.0)
    pr.add_argument("--spot", type=float, default=100.0)
    pr.add_argument("--rate", type=float, default=0.03)
    pr.add_argument("--volatility", type=float, default=0.25)
    pr.add_argument("--maturity", type=float, default=1.0)
    pr.add_argument("--qubits", type=int, default=5, help="grid qubits (2^n price points)")
    pr.add_argument("--width", type=float, default=3.0, help="grid half-width in sd of log S_T")
    pr.add_argument("--method", choices=["canonical", "mlae", "iqae"], default="iqae")
    pr.add_argument("--epsilon", type=float, default=1e-3, help="IQAE target accuracy on a")
    pr.add_argument("--alpha", type=float, default=0.05, help="IQAE: 1 - confidence")
    pr.add_argument("--powers", type=int, default=7, help="MLAE schedule length")
    pr.add_argument("--evaluation-qubits", type=int, default=8, help="canonical QAE")
    pr.add_argument("--shots", type=int, default=100)
    pr.add_argument("--seed", type=int, default=None)
    pr.set_defaults(func=_price)

    gr = sub.add_parser("grover", help="Grover search on a small register")
    gr.add_argument("--qubits", type=int, default=5)
    gr.add_argument("--marked", default="19", help="comma-separated marked items")
    gr.set_defaults(func=_grover)

    ex = sub.add_parser("experiments", help="rerun every experiment into results/")
    ex.add_argument("--results", type=Path, default=Path("results"))
    ex.set_defaults(func=lambda a: __import__("qopt.experiments").experiments.run_all(a.results))

    fi = sub.add_parser("figures", help="redraw docs/figures from results/")
    fi.add_argument("--results", type=Path, default=Path("results"))
    fi.add_argument("--out", type=Path, default=Path("docs/figures"))

    def _figures(a):
        from .figures import build_all

        for p in build_all(a.results, a.out):
            print("wrote", p)

    fi.set_defaults(func=_figures)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
