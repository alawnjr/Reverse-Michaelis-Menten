"""Reproduce the high-enzyme phase portrait and measure product half-time error."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass(frozen=True)
class Rates:
    binding: float = 2.0
    unbinding: float = 1.0
    catalysis: float = 1.0

    @property
    def km(self):
        return (self.unbinding + self.catalysis) / self.binding

    @property
    def ks(self):
        return self.unbinding / self.binding


S0 = 1.0
FIGURE_ENZYME = 4.5
PHASE_END = 10.0
RATES = Rates()
RTOL = 1e-9
ATOL = 1e-12
FULL_COLOR = "#14384d"
REVERSE_COLOR = "#a33f26"
STANDARD_COLOR = "#62529c"


def reaction_fluxes(s, e, c, rates):
    return rates.binding * e * s, rates.unbinding * c, rates.catalysis * c


def mass_action(t, state, e0, rates):
    s, c = state
    binding, unbinding, catalysis = reaction_fluxes(s, e0 - c, c, rates)
    return unbinding - binding, binding - unbinding - catalysis


def integrate(e0, end, *, event=None, dense=False, rtol=RTOL, atol=ATOL):
    solution = solve_ivp(
        lambda t, state: mass_action(t, state, e0, RATES),
        (0, end),
        (S0, 0),
        method="LSODA",
        events=event,
        dense_output=dense,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"Integration failed for e0={e0:g}: {solution.message}")
    s, c = solution.y
    p = S0 - s - c
    if np.min([s, c, e0 - c, p]) < -1e-8 or np.min(np.diff(p)) < -1e-8:
        raise RuntimeError(f"Concentration or product monotonicity check failed for e0={e0:g}")
    return solution


def half_product(t, state):
    s, c = state
    return S0 / 2 - s - c


half_product.terminal = True
half_product.direction = 1


def mm_half_time(e0):
    return (S0 / 2 + RATES.km * np.log(2)) / (RATES.catalysis * e0)


def full_half_time(e0, *, rtol=RTOL, atol=ATOL):
    end = max(mm_half_time(e0), 1 / RATES.catalysis)
    for _ in range(12):
        solution = integrate(e0, end, event=half_product, rtol=rtol, atol=atol)
        if solution.t_events[0].size:
            event_state = solution.y_events[0][0]
            if abs(half_product(0, event_state)) > 1e-8:
                raise RuntimeError(f"Product event residual too large for e0={e0:g}")
            return solution.t_events[0][0]
        end *= 2
    raise RuntimeError(f"Did not reach 50% product for e0={e0:g}")


def sweep():
    ratios = np.sort(np.append(np.geomspace(0.01, 100, 41), FIGURE_ENZYME / S0))
    rows = []
    for ratio in ratios:
        e0 = ratio * S0
        t_full = full_half_time(e0)
        t_mm = mm_half_time(e0)
        rows.append((ratio, e0, t_full, t_mm, 100 * (t_mm - t_full) / t_full))
    results = np.array(rows)
    if not np.isfinite(results).all() or np.any(results[:, 2:4] <= 0):
        raise RuntimeError("Nonfinite or nonpositive sweep times")
    return results


def verify(phase, results):
    def four_species(t, state):
        s, e, c, _ = state
        binding, unbinding, catalysis = reaction_fluxes(s, e, c, RATES)
        return (
            unbinding - binding,
            unbinding + catalysis - binding,
            binding - unbinding - catalysis,
            catalysis,
        )

    times = np.linspace(0, PHASE_END, 1001)
    initial = [S0, FIGURE_ENZYME, 0, 0]
    independent = solve_ivp(
        four_species, (0, PHASE_END), initial,
        t_eval=times, method="Radau", rtol=1e-11, atol=1e-14,
    )
    if not independent.success:
        raise RuntimeError(independent.message)
    s, e, c, p = independent.y
    free, complex_ = phase.sol(times)
    reconstructed = np.array([free, FIGURE_ENZYME - complex_, complex_, S0 - free - complex_])
    if not np.array_equal(reconstructed[:, 0], initial):
        raise RuntimeError("Incorrect initial conditions")
    enzyme_balance = np.max(np.abs(e + c - FIGURE_ENZYME))
    substrate_balance = np.max(np.abs(s + c + p - S0))
    cross_check = np.max(np.abs(independent.y - reconstructed))
    min_concentration = min(np.min(independent.y), np.min(reconstructed))
    min_product_step = min(np.min(np.diff(p)), np.min(np.diff(reconstructed[3])))

    ratios = results[:, 0]
    equal_concentration_index = np.argmin(np.abs(ratios - 1))
    phase_ratio_index = np.argmin(np.abs(ratios - FIGURE_ENZYME / S0))
    samples = results[[0, equal_concentration_index, phase_ratio_index, -1]]
    time_change = max(
        abs(full_half_time(e0, rtol=1e-11, atol=1e-14) / t_full - 1)
        for _, e0, t_full, _, _ in samples
    )
    if max(enzyme_balance, substrate_balance, cross_check, time_change) > 1e-7:
        raise RuntimeError("Conservation, independent solution, or convergence check failed")
    if min(min_concentration, min_product_step) < -1e-8:
        raise RuntimeError("Sampled concentration or product monotonicity check failed")

    low_error = abs(results[0, -1])
    high_time_error = abs(results[-1, 2] / (np.log(2) / RATES.catalysis) - 1)
    if low_error > 1 or high_time_error > 0.02:
        raise RuntimeError("Unexpected low- or high-enzyme limit")

    c_peak_time = brentq(lambda t: mass_action(t, phase.sol(t), FIGURE_ENZYME, RATES)[1], 0, 1)
    print(f"Complex peak at t={c_peak_time:.6f}, (s, c)={phase.sol(c_peak_time)}")
    print(f"At t=2, (s, c)={phase.sol(2)}")
    print(f"At t={PHASE_END:g}, (s, c)={phase.sol(PHASE_END)}")
    print(f"Maximum enzyme and substrate balance residuals: {enzyme_balance:.2e}, {substrate_balance:.2e}")
    print(f"Maximum discrepancy against independent four-species solve: {cross_check:.2e}")
    print(f"Minimum sampled concentration and product increment: {min_concentration:.2e}, {min_product_step:.2e}")
    print(f"Largest relative half-time change after tightening tolerances: {time_change:.2e}")
    print("Ratio       Full t50       MM t50       Signed error (%)")
    for ratio, _, t_full, t_mm, error in samples:
        print(f"{ratio:6g}     {t_full:11.6f}    {t_mm:11.6f}    {error:11.3f}")


def phase_figure(phase, destination):
    figure, ax = plt.subplots(figsize=(6.3, 3.65), layout="constrained")
    for constant, linestyle, color, label in (
        (RATES.km, ":", STANDARD_COLOR, r"Standard nullcline ($dc/dt=0$)"),
        (RATES.ks, "--", REVERSE_COLOR, r"Reverse nullcline ($ds/dt=0$)"),
    ):
        limit = brentq(lambda s: s + FIGURE_ENZYME * s / (constant + s) - S0, 0, S0)
        grid = np.linspace(0, limit, 250)
        ax.plot(grid, FIGURE_ENZYME * grid / (constant + grid), linestyle,
                color=color, linewidth=2, label=label)

    s, c = phase.sol(np.linspace(0, PHASE_END, 2001))
    ax.plot(s, c, color=FULL_COLOR, linewidth=2.2, label="Full mass-action trajectory")
    for start, end in ((0.048, 0.065), (0.85, 1.0)):
        ax.annotate("", xy=phase.sol(end), xytext=phase.sol(start),
                    arrowprops={"arrowstyle": "-|>", "color": FULL_COLOR, "lw": 1.8})
    ax.scatter([S0], [0], color=FULL_COLOR, s=22, zorder=4)
    ax.annotate("Start", (S0, 0), xytext=(-6, 16), textcoords="offset points", ha="right")
    ax.set(xlim=(0, 1.04), ylim=(-0.025, 1.01),
           xlabel="Free substrate, $s$ (concentration units)",
           ylabel="Complex, $c$ (concentration units)")
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 0, 1]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper right", frameon=False, fontsize=9)
    finish_figure(figure, ax, destination)


def error_figure(results, destination):
    figure, ax = plt.subplots(figsize=(6.3, 3.65), layout="constrained")
    ax.axhline(0, color="#677381", linewidth=1, linestyle="--")
    ax.plot(results[:, 0], results[:, 4], "o-", color=FULL_COLOR,
            markersize=3, linewidth=2)
    reference = results[results[:, 1] == FIGURE_ENZYME][0]
    ax.scatter(reference[0], reference[4], color=REVERSE_COLOR, s=38, zorder=4)
    ax.annotate("Figure 1 ratio",
                (reference[0], reference[4]), xytext=(13, 15), textcoords="offset points",
                color=REVERSE_COLOR, fontsize=10)
    ax.set(xscale="log", ylim=(-104, 7),
           xlabel="Initial enzyme-to-substrate ratio, $e_0/s_0$",
           ylabel="Signed half-time error (%)")
    finish_figure(figure, ax, destination)


def finish_figure(figure, ax, destination):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e7ec", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(destination, metadata={"CreationDate": None})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    outdir = parser.parse_args().outdir

    phase = integrate(FIGURE_ENZYME, PHASE_END, dense=True)
    results = sweep()
    verify(phase, results)

    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "half_times.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("e0_over_s0", "e0", "t50_full", "t50_mm", "signed_error_pct"))
        writer.writerows(results)
    phase_figure(phase, outdir / "phase_portrait.pdf")
    error_figure(results, outdir / "half_time_error.pdf")


if __name__ == "__main__":
    main()
