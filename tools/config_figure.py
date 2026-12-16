"""Figure of where each recording configuration places the cups and sets the light (sampled, no simulator).

    .venv-verify/bin/python tools/config_figure.py outputs/report/figures/recording_configs.png
"""

import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_sim import CONFIGS, sample_episode  # noqa: E402
from report_results import EVAL_AREA, EVAL_LIGHT  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "recording_configs.png")
rng = random.Random(0)
titles = {"default": "Iteration 1: course default", "wide": "Iteration 2: eval ranges"}
fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.4), gridspec_kw={"height_ratios": [1.15, 1]})
for col, name in enumerate(("default", "wide")):
    eps = [sample_episode(CONFIGS[name], rng) for _ in range(300)]
    ax = axes[0][col]
    for cup, color in (("blue_cup", "tab:blue"), ("pink_cup", "tab:pink")):
        x0, x1, y0, y1 = EVAL_AREA[cup]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", ec=color, lw=1.2))
        ax.scatter([e["pos"][cup][0] for e in eps], [e["pos"][cup][1] for e in eps], s=4, c=color, alpha=0.6,
                   label=cup.replace("_", " "))
    ax.set_title(titles[name])
    ax.set_aspect("equal")
    ax.set_xlim(8.76, 9.24)
    ax.set_ylim(6.34, 6.62)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax = axes[1][col]
    i0, i1, t0, t1 = EVAL_LIGHT
    ax.add_patch(Rectangle((i0, t0), i1 - i0, t1 - t0, fill=False, ls="--", ec="k"))
    ax.scatter([e["light"][0] for e in eps], [e["light"][1] for e in eps], s=4, c="tab:orange", alpha=0.6)
    ax.set_xlim(2000, 8500)
    ax.set_ylim(2700, 6800)
    ax.set_xlabel("light intensity")
    ax.set_ylabel("colour temp. [K]")
axes[0][0].legend(fontsize=8, loc="lower left")
fig.text(0.5, 0.005, "Dashed: evaluation ranges = coverage spec. Dots: 300 sampled resets.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 1))
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200)
print(out)
