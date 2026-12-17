"""Figure of the expert's success per blue-cup cell, from the CSVs written by tools/expert_map.py.

    .venv-verify/bin/python tools/expert_figure.py outputs/report/figures/expert_map.png \
        "Course expert" outputs/expert_map/course.csv "Corrected expert" outputs/expert_map/reach.csv
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

X0, Y0, CELL, CELLS = 8.80, 6.38, 0.05, 4

out, *pairs = sys.argv[1:]
panels = list(zip(pairs[::2], pairs[1::2]))
fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 0.6, 3.5), squeeze=False)
for ax, (label, path) in zip(axes[0], panels):
    hits = [[0] * CELLS for _ in range(CELLS)]
    runs = [[0] * CELLS for _ in range(CELLS)]
    for row in csv.DictReader(open(path)):
        i, j = (min(max(int((float(row[k]) - o) / CELL), 0), CELLS - 1) for k, o in (("blue_x", X0), ("blue_y", Y0)))
        hits[j][i] += int(row["success"])
        runs[j][i] += 1
    rate = [[100 * h / n if n else float("nan") for h, n in zip(*rows)] for rows in zip(hits, runs)]
    extent = (X0, X0 + CELLS * CELL, Y0, Y0 + CELLS * CELL)
    image = ax.imshow(rate, origin="lower", extent=extent, vmin=0, vmax=100, cmap="YlGn")
    for j in range(CELLS):
        for i in range(CELLS):
            ax.text(X0 + (i + 0.5) * CELL, Y0 + (j + 0.5) * CELL, f"{hits[j][i]}/{runs[j][i]}", ha="center", va="center", fontsize=8,
                    color="white" if runs[j][i] and hits[j][i] / runs[j][i] > 0.75 else "black")
    total, n = sum(map(sum, hits)), sum(map(sum, runs))
    ax.set_title(f"{label}: {total}/{n} ({100 * total / n:.0f}%)", fontsize=10)
    ax.set_xlabel("blue cup x [m]", fontsize=9)
    ax.set_ylabel("blue cup y [m] (robot at y = 6.0)" if ax is axes[0][0] else "", fontsize=9)
    ax.tick_params(labelsize=7)
fig.colorbar(image, ax=axes[0], label="success [%]", shrink=0.85)
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, bbox_inches="tight")
