"""Every figure in the README, rebuilt from the CSV files in results/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import fitted_slopes, read_csv  # noqa: E402

INK = "#1f2933"
BLUE = "#2f6fdf"
ORANGE = "#e8833a"
GREEN = "#2e9e6b"
RED = "#d64545"
GREY = "#9aa5b1"
PURPLE = "#7b5ea7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": "#e4e7eb",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "figure.dpi": 100,
    }
)

METHOD_COLOURS = {"Monte Carlo": GREY, "canonical QAE": PURPLE, "MLAE": BLUE, "IQAE": ORANGE}


def _save(fig, out: Path, name: str, rect=(0, 0, 1, 1)) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    fig.tight_layout(rect=rect)
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    return path


def convergence(results: Path, out: Path) -> Path:
    rows = read_csv(results / "convergence.csv")
    slopes = fitted_slopes(rows, "median_abs_error")
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, colour in METHOD_COLOURS.items():
        pts = [r for r in rows if r["method"] == method]
        ax.plot(
            [r["oracle_calls"] for r in pts],
            [r["median_abs_error"] for r in pts],
            "o-",
            color=colour,
            lw=2,
            ms=5,
            label=f"{method}  (slope {slopes[method]:.2f})",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        xlabel="oracle calls (one call = one run of the circuit A, or one Monte Carlo sample)",
        ylabel="median |price error|  (currency units)",
        title="Amplitude estimation: error ~ 1/N instead of 1/sqrt(N)",
    )
    ax.annotate(
        "one cent",
        xy=(12, 0.01),
        color=RED,
        fontsize=9,
        va="bottom",
    )
    ax.axhline(0.01, color=RED, ls=":", lw=1.2)
    ax.legend(loc="lower left", fontsize=9)
    return _save(fig, out, "convergence")


def price_vs_strike(results: Path, out: Path) -> Path:
    rows = read_csv(results / "price_vs_strike.csv")
    k = np.array([r["strike"] for r in rows])
    bs = np.array([r["black_scholes"] for r in rows])
    disc = np.array([r["discretised"] for r in rows])
    est = np.array([r["iqae"] for r in rows])
    lo = np.array([r["iqae_low"] for r in rows])
    hi = np.array([r["iqae_high"] for r in rows])
    fig, (ax, err) = plt.subplots(1, 2, figsize=(11, 4.4))
    fine = np.linspace(k.min(), k.max(), 200)
    from .experiments import MARKET
    from .market import black_scholes_call

    ax.plot(
        fine,
        [black_scholes_call(MARKET, x) for x in fine],
        color=INK,
        lw=1.5,
        label="Black-Scholes (exact)",
    )
    ax.plot(k, est, "o", color=ORANGE, ms=6, label="IQAE on a 5-qubit grid")
    ax.set(xlabel="strike K", ylabel="call price", title="Pricing a European call with IQAE")
    ax.legend()
    err.axhline(0, color=INK, lw=1)
    err.plot(k, disc - bs, "s-", color=GREY, ms=4, label="grid price - Black-Scholes")
    err.errorbar(
        k,
        est - bs,
        yerr=[est - lo, hi - est],
        fmt="o",
        color=ORANGE,
        ms=4,
        capsize=2,
        label="IQAE - Black-Scholes (95% interval)",
    )
    err.set(
        xlabel="strike K",
        ylabel="error (currency units)",
        title="Error vs Black-Scholes: grid offset + estimator noise",
    )
    err.legend(fontsize=9)
    return _save(fig, out, "price_vs_strike")


def discretisation(results: Path, out: Path) -> Path:
    rows = read_csv(results / "discretisation.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for width, colour in ((3.0, ORANGE), (4.0, BLUE), (5.0, GREEN)):
        pts = [r for r in rows if r["width_sd"] == width]
        ax.plot(
            [r["qubits"] for r in pts],
            [r["abs_error"] for r in pts],
            "o-",
            color=colour,
            lw=2,
            ms=5,
            label=f"grid spans ±{width:.0f} sd of log S_T",
        )
    ax.set_yscale("log")
    ax.axhline(0.01, color=RED, ls=":", lw=1.2)
    ax.text(12, 0.012, "one cent", color=RED, fontsize=9, ha="right")
    ax.set(
        xlabel="qubits for the price grid (2^n points)",
        ylabel="|grid price - Black-Scholes|",
        title="Discretisation error, K = 105",
    )
    ax.legend()
    return _save(fig, out, "discretisation")


def noise(results: Path, out: Path) -> Path:
    curves = read_csv(results / "noise_curves.csv")
    est = read_csv(results / "noise_mlae.csv")
    rates = sorted({r["cx_error"] for r in curves})
    colours = dict(zip(rates, (INK, BLUE, GREEN, ORANGE, RED), strict=True))
    label = {r: "no noise" if r == 0 else f"CX error {r:g}" for r in rates}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6))
    for rate in rates:
        pts = [r for r in curves if r["cx_error"] == rate]
        ax.plot(
            [r["k"] for r in pts],
            [r["p_good"] for r in pts],
            "o-",
            ms=3,
            lw=1.4,
            color=colours[rate],
            label=label[rate],
        )
    ax.axhline(0.5, color=GREY, ls="--", lw=1)
    ax.set(
        xlabel="Grover iterations k (38 CX gates each)",
        ylabel="P(ancilla = 1)",
        title="Noise flattens the Grover oscillation to 1/2",
    )
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5)
    for rate in rates:
        for method, style in (("MLAE", "-"), ("noise-aware MLAE", "--")):
            pts = [r for r in est if r["cx_error"] == rate and r["method"] == method]
            if method == "noise-aware MLAE":
                pts = [r for r in pts if r["deepest_k"] >= 2]  # needs 3+ depths to fit the decay
            bx.plot(
                [max(r["deepest_k"], 0.5) for r in pts],
                [r["median_abs_error"] for r in pts],
                style,
                marker="o",
                ms=4,
                lw=1.6,
                color=colours[rate],
            )
    bx.set_xscale("log", base=2)
    bx.set_yscale("log")
    bx.set_xticks([0.5, 1, 2, 4, 8, 16])
    bx.set_xticklabels(["0", "1", "2", "4", "8", "16"])
    bx.set(
        xlabel="deepest k in the MLAE schedule",
        ylabel="median |price error|",
        title="Deeper circuits help only if noise is modelled\n(colours as on the left)",
    )
    from matplotlib.lines import Line2D

    bx.legend(
        handles=[
            Line2D([], [], color=INK, ls="-", label="MLAE (assumes no noise)"),
            Line2D([], [], color=INK, ls="--", label="noise-aware MLAE (fits a decay rate)"),
        ],
        fontsize=9,
        loc="lower left",
    )
    return _save(fig, out, "noise")


def grover(results: Path, out: Path) -> Path:
    rows = read_csv(results / "grover.csv")
    problems = list(dict.fromkeys(r["problem"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, name, colour in zip(axes, problems, (PURPLE, BLUE), strict=True):
        pts = [r for r in rows if r["problem"] == name]
        theta = np.arcsin(np.sqrt(pts[0]["formula"]))
        k = np.linspace(0, 12, 400)
        ax.plot(
            k, np.sin((2 * k + 1) * theta) ** 2, color=GREY, lw=1.5, label="sin^2((2k+1) theta)"
        )
        ax.plot(
            [r["k"] for r in pts],
            [r["circuit"] for r in pts],
            "o",
            color=colour,
            ms=6,
            label="circuit simulation",
        )
        ax.set(xlabel="Grover iterations k", title=name)
    axes[0].set_ylabel("P(good outcome)")
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], color=GREY, lw=1.5, label="formula sin^2((2k+1) theta)"),
            Line2D(
                [], [], color=INK, marker="o", ls="", label="statevector simulation of the circuit"
            ),
        ],
        loc="lower center",
        ncol=2,
        fontsize=9,
    )
    return _save(fig, out, "grover", rect=(0, 0.08, 1, 1))


def qae_histogram(results: Path, out: Path) -> Path:
    rows = read_csv(results / "qae_histogram.csv")
    y = np.array([r["y"] for r in rows])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        y - 0.2,
        [r["simulated"] for r in rows],
        width=0.4,
        color=BLUE,
        label="phase-estimation circuit (Aer, 20,000 shots)",
    )
    ax.bar(y + 0.2, [r["exact"] for r in rows], width=0.4, color=ORANGE, label="exact formula")
    m = len(rows)
    true = np.arcsin(np.sqrt(rows[0]["true_a"])) / np.pi * m
    for pos in (true, m - true):
        ax.axvline(pos, color=RED, ls=":", lw=1.2)
    ax.text(true + 0.4, ax.get_ylim()[1] * 0.9, "true amplitude", color=RED, fontsize=9)
    ax.set(
        xlabel="measured y  (estimate a = sin^2(pi y / 32))",
        ylabel="probability",
        title="Canonical QAE, 5 evaluation qubits: circuit vs theory",
    )
    ax.legend(fontsize=9, loc="center")
    return _save(fig, out, "qae_histogram")


def build_all(results: Path, out: Path) -> list[Path]:
    return [
        convergence(results, out),
        price_vs_strike(results, out),
        discretisation(results, out),
        noise(results, out),
        grover(results, out),
        qae_histogram(results, out),
    ]
