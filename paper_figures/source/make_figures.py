"""Vector versions (PDF + SVG) of the paper's Figures 2-4, drawn from figure_data.json.

  python paper_figures/source/make_figures.py        # writes paper_figures/fig{2,3,4}_*.{pdf,svg}

figure_data.json holds the plotted values, computed from the v3 runs (results/final, seeds 0-9):
  fig2/fig3c : evaluation return, mean over seeds of each seed's mean within every 5% of the budget
  fig3r      : teacher Q(s0) / discounted return of its greedy policy, median over seeds after each teacher run
  fig4       : largest Bellman target of any teacher run (before clipping) per seed, with that seed's AUC
Sized for a 5.5-inch text width (NeurIPS). Times New Roman for text and math (Ubuntu: apt install ttf-mscorefonts-installer), embedded as TrueType so the
PDF text stays editable.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
D = json.loads((HERE / "figure_data.json").read_text())

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.grid": True, "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
})
GRAY, BLUE, ORANGE, REF = "#a9a9a2", "#2a6fdb", "#e8622c", "#666666"
W = 5.5  # text width, inches


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def series(rows, **match):
    rs = [r for r in rows if all(r[k] == v for k, v in match.items())]
    return np.array([r["s"] for r in rs]), np.array([r["v"] for r in rs])


# ---------- Figure 2: warm vs cold on the original-reward Acrobot
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.1))
for m, c, lab, lw in [("D", GRAY, "DQN", 1.2), ("C", ORANGE, "cold start", 1.5), ("W", BLUE, "warm start (PHI-DQN)", 1.6)]:
    x, y = series(D["fig3c"], m=m)
    a.plot(x, y, color=c, lw=lw, marker="o", ms=2.2, label=lab)
a.set(xlim=(0, 102), ylim=(-510, -100), xlabel="% of budget (10k steps)", ylabel="evaluation return",
      title="Student evaluation return")
a.set_xticks([0, 25, 50, 75, 100])
n = np.arange(1, 21)
b.plot(n, 1 - 0.99 ** (10 * n + 1), color=REF, lw=1.0, ls=(0, (4, 3)), label=r"$n$·$K$-step bound 1 − $\gamma^{10n+1}$")
for m, c in [("C", ORANGE), ("W", BLUE)]:
    rs = [r for r in D["fig3r"] if r["m"] == m]
    b.plot([r["n"] for r in rs], [r["r"] for r in rs], color=c, lw=1.6 if m == "W" else 1.5, marker="o", ms=2.2)
b.set(xlim=(0.5, 20.5), ylim=(0, 1.02), xlabel="teacher run $n$", ylabel=r"$Q_T(s_0)$ / discounted return",
      title="Teacher value / its return")
b.set_xticks([1, 5, 10, 15, 20])
h1, l1 = a.get_legend_handles_labels()
h2, l2 = b.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.2)
fig.tight_layout(w_pad=2.0)
save(fig, "fig2_warm_vs_cold_acrobot")

# ---------- Figure 3: learning curves against DQN on the three ICR-RL tasks
fig, axes = plt.subplots(1, 3, figsize=(W, 1.85))
for ax, (e, title) in zip(axes, [("cp", "CartPole (50k steps)"), ("mc", "MountainCar (50k steps)"), ("ac", "Acrobot (10k steps)")]):
    for m, c, lab, lw in [("D", GRAY, "DQN", 1.2), ("B", BLUE, "PHI-DQN", 1.6)]:
        x, y = series(D["fig2"], e=e, m=m)
        ax.plot(x, y, color=c, lw=lw, marker="o", ms=2.0, label=lab)
    ax.set(title=title, xlim=(0, 102), xlabel="% of budget")
    ax.set_xticks([0, 50, 100])
axes[0].set_ylabel("evaluation return")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
fig.tight_layout(w_pad=1.2)
save(fig, "fig3_learning_curves_vs_dqn")

# ---------- Figure 4: largest pre-clip target per seed, margin/MSE x clip
VS = [("MC", "margin, clip (PHI-DQN)"), ("MN", "margin, no clip"), ("SC", "MSE, clip"), ("SN", "MSE, no clip")]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True)
for ax, (e, title, bound) in zip(axes, [("mc", "MountainCar", 100), ("cp", "CartPole", 200)]):
    for i, (m, _) in enumerate(VS):
        rs = [r for r in D["fig4"] if r["e"] == e and r["m"] == m]
        y = len(VS) - 1 - i + np.array([0.12 if r["i"] % 2 else -0.12 for r in rs])
        ax.scatter([r["p"] for r in rs], y, s=12, color=BLUE if m[0] == "M" else ORANGE, alpha=0.8, lw=0, zorder=3)
    ax.axvline(bound, color=REF, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.set_xscale("log")
    ax.set(xlim=(10, 1e19), title=f"{title} (bound {bound}, dashed)", xlabel="largest target before clipping")
    ax.set_xticks([1e1, 1e5, 1e9, 1e13, 1e17])
    ax.grid(axis="y", visible=False)
    ax.minorticks_off()
axes[0].set_yticks(range(len(VS)))
axes[0].set_yticklabels([t for _, t in VS][::-1])
axes[0].set_ylim(-0.6, len(VS) - 0.4)
fig.tight_layout(w_pad=1.5)
save(fig, "fig4_q_explosion_clip")
print("written:", sorted(p.name for p in OUT.glob("fig[234]_*.*") if p.suffix in (".pdf", ".svg")))
