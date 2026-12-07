"""Build figures and tables from the v3 per-seed CSV exports."""

import argparse
import csv
from collections import defaultdict
from math import log10
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

PROJECT = Path(__file__).resolve().parents[1]
ENVS = {
    "icr_cartpole": ("CartPole", "shaped", 50_000, 200),
    "icr_mountaincar": ("MountainCar", "shaped", 50_000, 100),
    "icr_acrobot": ("Acrobot", "shaped", 10_000, 200),
    "acrobot": ("Acrobot", "original", 10_000, 100),
    "lunarlander": ("LunarLander", "original", 100_000, None),
}
MAIN = ("icr_cartpole", "acrobot", "lunarlander")
ALL = tuple(ENVS)
BASELINES = ("best", "adaptive", "dqn", "icr_rl", "ppo", "trpo")
TRANSFER = ("best", "margin_noclip", "mse_clip", "mse_noclip")
METHODS = {
    "best": ("PHI-DQN", "#2266c1", "-"),
    "adaptive": ("PHI-DQN (adaptive)", "#123e7c", "-."),
    "dqn": ("DQN", "#686968", ":"),
    "icr_rl": ("ICR-RL", "#208851", "--"),
    "ppo": ("PPO", "#8056ba", ":"),
    "trpo": ("TRPO", "#8a622e", "-."),
    "margin_noclip": ("Margin", "#3a7eb9", "--"),
    "mse_clip": ("MSE + clip", "#e46e32", "-"),
    "mse_noclip": ("MSE", "#a84223", "--"),
}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.linewidth": 0.45,
    "grid.color": "#dddddd", "pdf.fonttype": 42,
})


def rows(directory, name):
    with (directory / name).open(newline="") as file:
        yield from csv.DictReader(file)


def check_seeds(data):
    if set(data) != set(range(10)):
        raise ValueError(f"Expected seeds 0–9, got {sorted(data)}")


def save(fig, name):
    fig.savefig(PROJECT / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def pending(ax):
    ax.set_axis_off()
    ax.text(0.5, 0.5, "Runs pending", ha="center", va="center", transform=ax.transAxes, color="#555555")


def learning_curves(data, envs, methods, output, transfer=False, show_rewards=True):
    nrows = 1 if len(envs) == 3 else 2
    fig, grid = plt.subplots(nrows, 3, figsize=(5.5, 1.78 if nrows == 1 else 3.65), layout="constrained")
    legend = {}
    for ax, env in zip(grid.flat, envs):
        name, reward, budget, _ = ENVS[env]
        ax.set_title(f"{name} ({reward})" if show_rewards else name)
        for method in methods:
            runs = data.get((env, method))
            if not runs:
                continue
            check_seeds(runs)
            stride = budget // 100
            steps = list(range(stride, budget + 1, stride))
            if any(sorted(run) != steps for run in runs.values()):
                raise ValueError(f"Unexpected evaluation steps for {env}/{method}")
            values = [mean(mean(run[step] for step in steps[i:i + 5]) for run in runs.values())
                      for i in range(0, 100, 5)]
            label, color, style = METHODS[method]
            if transfer and method == "best":
                label = "Margin + clip"
            line, = ax.plot(steps[4::5], values, color=color, ls=style, lw=1.55, label=label)
            legend.setdefault(method, line)
        if not ax.lines:
            pending(ax)
            continue
        ax.set_xlim(0, budget * 1.02)
        ax.set_xticks([budget * i / 4 for i in range(5)])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x / 1000:g}k"))
    for ax in list(grid.flat)[len(envs):]:
        ax.set_axis_off()
    handles = [legend[method] for method in methods if method in legend]
    fig.legend(handles=handles, loc="outside upper center", ncols=min(6, len(handles)),
               frameon=False, columnspacing=0.95, handlelength=1.7, borderaxespad=0.2)
    fig.supxlabel("Training environment steps", fontsize=9)
    fig.supylabel("Evaluation return", fontsize=9)
    save(fig, output)


def teacher_horizon(data):
    fig, ax = plt.subplots(figsize=(4.5, 1.9), layout="constrained")
    warm = [row for row in data if row["method_id"] == "best"]
    ax.plot([int(row["step"]) for row in warm],
            [float(row["bound_1_minus_gamma_pow_10n_plus_1"]) for row in warm],
            color="#686968", ls="--", label=r"Warm-start reference $1-\gamma^{10n+1}$")

    series = [
        ("best", "Warm start", "-", "o", None),
        ("icr_rl", "ICR-RL", ":", "s", None),
    ]
    for method, label, linestyle, marker, markevery in series:
        runs = sorted((row for row in data if row["method_id"] == method),
                      key=lambda row: int(row["step"]))
        ax.plot([int(row["step"]) for row in runs],
                [float(row["median_ratio_q_s0_over_disc_return"]) for row in runs],
                color=METHODS[method][1], ls=linestyle, marker=marker, ms=3.5,
                markerfacecolor="white" if method == "icr_rl" else METHODS[method][1],
                markevery=markevery, label=label)
    ax.set(xlabel="Training environment steps", ylabel="Value / discounted return",
           xlim=(0, 10200), ylim=(0, 1.02))
    ax.set_xticks([0, 2000, 4000, 6000, 8000, 10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x / 1000:g}k"))
    ax.legend(frameon=False, loc="upper left")
    save(fig, "teacher_horizon")


def peak_targets(data):
    peaks = defaultdict(dict)
    for row in data:
        env, method = row["env_id"], row["method_id"]
        if env not in ENVS or method not in TRANSFER:
            continue
        seed = int(row["seed"])
        size = max(abs(float(row["target_min"])), abs(float(row["target_max"])))
        peaks[env, method][seed] = max(peaks[env, method].get(seed, 0), size)
    fig, grid = plt.subplots(2, 3, figsize=(5.5, 2.95), layout="constrained")
    labels = ("Margin + clip", "Margin", "MSE + clip", "MSE")
    ticks = {
        "icr_cartpole": [200, 1e3, 1e4, 1e5],
        "icr_mountaincar": [1e2, 1e6, 1e10, 1e14, 1e18],
        "icr_acrobot": [80, 100, 150, 200],
        "acrobot": [50, 60, 80, 100],
    }
    for i, (ax, env) in enumerate(zip(grid.flat, ALL)):
        name, reward, _, nominal_bound = ENVS[env]
        ax.set_title(f"{name} ({reward})")
        for j, method in enumerate(TRANSFER):
            values = peaks.get((env, method))
            if not values:
                continue
            check_seeds(values)
            ax.scatter(list(values.values()), [j + (seed - 4.5) * 0.032 for seed in values],
                       color=METHODS[method][1], s=12, alpha=0.82, linewidths=0, zorder=3)
        if not ax.collections:
            pending(ax)
            continue
        if nominal_bound:
            ax.axvline(nominal_bound, ls="--", lw=0.85, color="#555555")
        ax.set_xscale("log")
        if env in ticks:
            ax.set_xticks(ticks[env])
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda x, _: f"{x:g}" if x < 1000 else r"$10^{" + f"{log10(x):.0f}" + "}$"
            ))
        ax.minorticks_off()
        ax.set_yticks(range(len(TRANSFER)), labels=labels if i % 3 == 0 else [""] * len(labels))
        ax.set_ylim(3.4, -0.4)
        ax.grid(axis="y", visible=False)
    grid[1, 2].set_axis_off()
    fig.supxlabel("Peak absolute target before clipping", fontsize=9)
    save(fig, "full_bellman_targets")


def auc_table(scores, envs, methods, output, transfer=False, show_rewards=True):
    lines = [r"\setlength{\tabcolsep}{2pt}", r"\small",
             r"\begin{tabular}{l" + "c" * len(envs) + "}", r"\toprule",
             " & ".join(["Method"] + [ENVS[env][0] for env in envs]) + r" \\"]
    if show_rewards:
        lines.append(" & ".join([""] + [ENVS[env][1] for env in envs]) + r" \\")
    lines.append(r"\midrule")
    for method in methods:
        cells = ["Margin + clip" if transfer and method == "best" else METHODS[method][0]]
        for env in envs:
            values = scores.get((env, method))
            if values:
                check_seeds(values)
                samples = list(values.values())
                cell = f"{mean(samples):.1f}\\pm{stdev(samples):.1f}"
                cells.append("$" + cell + "$")
            else:
                cells.append("---")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (PROJECT / "tables" / f"{output}.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing v3 experiment CSVs")
    directory = parser.parse_args().data
    curves = defaultdict(lambda: defaultdict(dict))
    for row in rows(directory, "per_seed_evals.csv"):
        key = row["env_id"], row["method_id"]
        curves[key][int(row["seed"])][int(row["step"])] = float(row["student_return"])
    scores = defaultdict(dict)
    for row in rows(directory, "per_seed_runs.csv"):
        key = row["env_id"], row["method_id"]
        scores[key][int(row["seed"])] = float(row["auc"])
    learning_curves(curves, MAIN, BASELINES, "main_learning_curves", show_rewards=False)
    learning_curves(curves, ALL, BASELINES, "full_learning_curves")
    learning_curves(curves, ALL, TRANSFER, "full_transfer_curves", transfer=True)
    teacher_horizon(list(rows(directory, "fig2_right_teacher_value_ratio.csv")))
    peak_targets(rows(directory, "per_seed_teacher_runs.csv"))
    auc_table(scores, MAIN, BASELINES, "main_auc", show_rewards=False)
    auc_table(scores, ALL, BASELINES, "full_auc")
    auc_table(scores, MAIN, TRANSFER, "main_transfer_auc", transfer=True, show_rewards=False)
    auc_table(scores, ALL, TRANSFER, "full_transfer_auc", transfer=True)


if __name__ == "__main__":
    main()
