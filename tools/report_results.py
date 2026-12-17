"""Turn datasets, verification stores and rollout logs into the report's tables and figures.

Runs in the general environment (or the light .venv-verify on a laptop): no simulator, no GPU.

    python tools/report_results.py \
        --run "ACT it1" datasets/$HF_USER/g1-cupstack-it1 stores/g1-cupstack-it1 outputs/rollout/<it1>.jsonl \
        --run "ACT it2" datasets/$HF_USER/g1-cupstack-it2 stores/g1-cupstack-it2 outputs/rollout/<it2>.jsonl \
        --out outputs/report

Writes into <out>/figures/ and <out>/generated/:
  results_table.tex        success rate per checkpoint, 95% Wilson interval, in/out of dataset coverage
  axis_table.tex           success inside / outside coverage for each axis separately
  results.json             the same numbers, machine readable
  positions_<label>.png    dataset start positions vs rollout runs (success / failure) per cup
  positions_all.png        both cups and every checkpoint in one figure
  lighting_<label>.png     the same for the light (intensity, colour temperature)
  success_summary.png      success overall / inside coverage / outside coverage per checkpoint
  dataset_coverage.png     start positions of every dataset side by side
Optional: --loss LABEL CSV (a W&B "Export CSV" of the training loss) adds loss_curves.png.

"Inside coverage" means covered on every axis of the specs (the COMBINED block of `store.py compare`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from data_verification import compare_store  # noqa: E402
from data_verification.rollout_log import read_rollout_log  # noqa: E402
from data_verification.store import open_store  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SPECS = [REPO / "my_specs" / n for n in ("object_pose.ttl", "image_augmentation.ttl", "object_property.ttl")]
CUPS = ("blue_cup", "pink_cup")
# Evaluation ranges (eval/cup_stacking_eval.py): nominal +- 0.10 m, light ranges.
EVAL_AREA = {"blue_cup": (8.80, 9.00, 6.38, 6.58), "pink_cup": (9.00, 9.20, 6.38, 6.58)}
EVAL_LIGHT = (2500.0, 8000.0, 3000.0, 6500.0)
GRID = 4  # cells per side in my_specs/object_pose.ttl
LIGHT_BINS = 3


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}\\%)" if n else "--"


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def dataset_starts(root: Path) -> list[dict]:
    """Initial cup positions and light of every episode (first recorded frame)."""
    cols = ["episode_index", "frame_index", *(f"object_position.{c}" for c in CUPS), "lighting.rect_light"]
    first: dict[int, dict] = {}
    for f in sorted((root / "data").glob("chunk-*/*.parquet")):
        table = pq.read_table(f, columns=[c for c in cols if c in pq.read_schema(f).names]).to_pylist()
        for row in table:
            e = row["episode_index"]
            if e not in first or row["frame_index"] < first[e]["frame_index"]:
                first[e] = row
    return [first[e] for e in sorted(first)]


def analyse(label: str, dataset: Path, store_dir: Path, log_path: Path) -> dict:
    log = read_rollout_log(log_path)
    runs = log.finished_runs
    result = compare_store(open_store(store_dir), SPECS, [log_path], write=False)
    inside: set[int] | None = None
    per_axis = {}
    for comp in result.comparisons:
        if comp.errors:
            raise SystemExit(f"{label}: compare {comp.spec}: {comp.errors}")
        ids = set(comp.inside_runs)
        per_axis[comp.spec] = ids
        inside = ids if inside is None else inside & ids
    inside = inside or set()
    ok = {r.index for r in runs if r.succeeded}
    n, k = len(runs), len(ok)
    n_in, k_in = len(inside), len(ok & inside)
    lo, hi = wilson(k, n)
    axis_stats = {
        spec: {"inside_runs": len(ids), "inside_successes": len(ok & ids),
               "outside_runs": n - len(ids), "outside_successes": k - len(ok & ids)}
        for spec, ids in per_axis.items()
    }
    return {
        "label": label,
        "dataset": str(dataset),
        "rollout_log": str(log_path),
        "seed": log.header.get("seed"),
        "episodes": len(dataset_starts(dataset)),
        "runs": n,
        "successes": k,
        "success_rate": k / n if n else None,
        "wilson95": [lo, hi],
        "inside": {"runs": n_in, "successes": k_in},
        "outside": {"runs": n - n_in, "successes": k - k_in},
        "per_axis": axis_stats,
        "aborted": log.aborted,
        "_runs": runs,
        "_inside": inside,
    }


def plot_positions(res: dict, out: Path) -> None:
    starts = dataset_starts(Path(res["dataset"]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, cup in zip(axes, CUPS):
        x0, x1, y0, y1 = EVAL_AREA[cup]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1.2, ec="k", label="eval area / spec"))
        for i in range(1, GRID):
            ax.axvline(x0 + i * (x1 - x0) / GRID, color="0.85", lw=0.6, zorder=0)
            ax.axhline(y0 + i * (y1 - y0) / GRID, color="0.85", lw=0.6, zorder=0)
        key = f"object_position.{cup}"
        pts = [s[key] for s in starts if s.get(key)]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=8, c="0.6", label=f"dataset ({len(pts)})")
        for ok, marker, color, name in ((True, "o", "tab:green", "rollout success"), (False, "x", "tab:red", "rollout failure")):
            rs = [r for r in res["_runs"] if r.succeeded == ok and cup in r.object_positions]
            ax.scatter([r.object_positions[cup][0] for r in rs], [r.object_positions[cup][1] for r in rs],
                       s=30, marker=marker, c=color, label=f"{name} ({len(rs)})")
        ax.set_title(cup.replace("_", " "))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal")
        ax.set_xlim(x0 - 0.04, x1 + 0.04)
        ax.set_ylim(y0 - 0.04, y1 + 0.04)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, frameon=False)
    fig.suptitle(f"{res['label']}: start positions, success {res['successes']}/{res['runs']}")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_positions_all(results: list[dict], out: Path) -> None:
    """Both cups (rows) and every checkpoint (columns) in one figure."""
    fig, axes = plt.subplots(2, len(results), figsize=(3.1 * len(results), 6.3), squeeze=False)
    for col, res in enumerate(results):
        starts = dataset_starts(Path(res["dataset"]))
        for row, cup in enumerate(CUPS):
            ax, (x0, x1, y0, y1) = axes[row][col], EVAL_AREA[cup]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1, ec="k"))
            for i in range(1, GRID):
                ax.plot([x0 + i * (x1 - x0) / GRID] * 2, [y0, y1], color="0.85", lw=0.6, zorder=0)
                ax.plot([x0, x1], [y0 + i * (y1 - y0) / GRID] * 2, color="0.85", lw=0.6, zorder=0)
            pts = [s[f"object_position.{cup}"] for s in starts if s.get(f"object_position.{cup}")]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=5, c="0.65", label="demonstrations")
            for ok, marker, color, name in ((True, "o", "tab:green", "rollout success"), (False, "x", "tab:red", "rollout failure")):
                rs = [r for r in res["_runs"] if r.succeeded == ok and cup in r.object_positions]
                ax.scatter([r.object_positions[cup][0] for r in rs], [r.object_positions[cup][1] for r in rs],
                           s=22, marker=marker, c=color, label=name)
            ax.set_aspect("equal")
            ax.set_xlim(x0 - 0.015, x1 + 0.015)
            ax.set_ylim(y0 - 0.015, y1 + 0.015)
            ax.tick_params(labelsize=7)
            ax.set_ylabel(f"{cup.replace('_', ' ')}: y [m]" if col == 0 else "", fontsize=9)
            ax.set_xlabel("x [m]" if row else "", fontsize=9)
            if row == 0:
                ax.set_title(f"{res['label']}: {res['successes']}/{res['runs']}", fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_lighting(res: dict, out: Path) -> None:
    starts = dataset_starts(Path(res["dataset"]))
    i0, i1, t0, t1 = EVAL_LIGHT
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.add_patch(Rectangle((i0, t0), i1 - i0, t1 - t0, fill=False, ls="--", ec="k", label="eval range / spec"))
    for i in range(1, LIGHT_BINS):
        ax.axvline(i0 + i * (i1 - i0) / LIGHT_BINS, color="0.85", lw=0.6, zorder=0)
        ax.axhline(t0 + i * (t1 - t0) / LIGHT_BINS, color="0.85", lw=0.6, zorder=0)
    pts = [s["lighting.rect_light"] for s in starts if s.get("lighting.rect_light")]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=8, c="0.6", label=f"dataset ({len(pts)})")
    for ok, marker, color, name in ((True, "o", "tab:green", "success"), (False, "x", "tab:red", "failure")):
        rs = [r for r in res["_runs"] if r.succeeded == ok and "rect_light" in r.lighting]
        ax.scatter([r.lighting["rect_light"][0] for r in rs], [r.lighting["rect_light"][1] for r in rs],
                   s=30, marker=marker, c=color, label=f"rollout {name} ({len(rs)})")
    ax.set_xlabel("intensity")
    ax.set_ylabel("colour temperature [K]")
    ax.set_title(f"{res['label']}: lighting")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_summary(results: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    groups = (("all runs", lambda r: (r["successes"], r["runs"])),
              ("inside coverage", lambda r: (r["inside"]["successes"], r["inside"]["runs"])),
              ("outside coverage", lambda r: (r["outside"]["successes"], r["outside"]["runs"])))
    width = 0.8 / len(results)
    for j, res in enumerate(results):
        xs, ys, errs, texts = [], [], [[], []], []
        for g, (_, f) in enumerate(groups):
            k, n = f(res)
            p = k / n if n else 0.0
            lo, hi = wilson(k, n) if n else (0.0, 0.0)
            xs.append(g + (j - (len(results) - 1) / 2) * width)
            ys.append(100 * p)
            errs[0].append(100 * (p - lo))
            errs[1].append(100 * (hi - p))
            texts.append(f"{k}/{n}")
        ax.bar(xs, ys, width * 0.95, yerr=errs, capsize=3, label=res["label"])
        for x, y, up, t in zip(xs, ys, errs[1], texts):
            ax.text(x, y + up + 2, t if t != "0/0" else "no runs", ha="center", fontsize=7)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("success rate [%]")
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(fontsize=8, ncols=len(results), loc="upper center", frameon=False)
    ax.set_title("Rollout success (95% Wilson interval)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_dataset_coverage(results: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4), squeeze=False)
    for ax, res in zip(axes[0], results):
        starts = dataset_starts(Path(res["dataset"]))
        for cup, color in zip(CUPS, ("tab:blue", "tab:pink")):
            x0, x1, y0, y1 = EVAL_AREA[cup]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", ec=color))
            pts = [s[f"object_position.{cup}"] for s in starts if s.get(f"object_position.{cup}")]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=6, c=color, label=cup.replace("_", " "))
        ax.set_title(f"{res['label']}: {res['episodes']} episodes")
        ax.set_aspect("equal")
        ax.set_xlim(8.76, 9.24)
        ax.set_ylim(6.34, 6.62)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    axes[0][0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_loss(curves: list[tuple[str, Path]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for label, path in curves:
        rows = list(csv.DictReader(open(path)))
        if not rows:
            continue
        step_key = next((k for k in rows[0] if k in ("Step", "_step", "train/steps", "step")), list(rows[0])[0])
        loss_key = next((k for k in rows[0] if k.endswith("loss") and "MIN" not in k and "MAX" not in k), None)
        if loss_key is None:
            raise SystemExit(f"{path}: no loss column in {list(rows[0])}")
        pts = [(float(r[step_key]), float(r[loss_key])) for r in rows if r.get(loss_key) not in ("", None)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=label, lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def latex_table(results: list[dict]) -> str:
    lines = [
        "% Generated by tools/report_results.py -- do not edit by hand.",
        "\\begin{tabular}{lrcccc}\\toprule",
        "Checkpoint & Episodes & Success & 95\\% CI & Inside coverage & Outside coverage \\\\\\midrule",
    ]
    for r in results:
        lo, hi = r["wilson95"]
        lines.append(
            f"{r['label']} & {r['episodes']} & {pct(r['successes'], r['runs'])} & "
            f"[{100 * lo:.0f}, {100 * hi:.0f}]\\% & {pct(r['inside']['successes'], r['inside']['runs'])} & "
            f"{pct(r['outside']['successes'], r['outside']['runs'])} \\\\"
        )
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def latex_axis_table(results: list[dict]) -> str:
    specs = list(results[0]["per_axis"])
    lines = [
        "% Generated by tools/report_results.py -- do not edit by hand.",
        "\\begin{tabular}{ll" + "c" * len(results) + "}\\toprule",
        "Axis & Runs & " + " & ".join(r["label"] for r in results) + " \\\\\\midrule",
    ]
    for spec in specs:
        for side in ("inside", "outside"):
            cells = [pct(r["per_axis"][spec][f"{side}_successes"], r["per_axis"][spec][f"{side}_runs"]) for r in results]
            name = spec.replace("_", "\\_") if side == "inside" else ""
            lines.append(f"{name} & {side} & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=4, action="append", required=True, metavar=("LABEL", "DATASET", "STORE", "ROLLOUT_LOG"))
    ap.add_argument("--loss", nargs=2, action="append", default=[], metavar=("LABEL", "CSV"))
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "report")
    args = ap.parse_args()

    figs, gen = args.out / "figures", args.out / "generated"
    figs.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)

    results = [analyse(label, Path(d), Path(s), Path(l)) for label, d, s, l in args.run]
    for res in results:
        plot_positions(res, figs / f"positions_{slug(res['label'])}.png")
        plot_lighting(res, figs / f"lighting_{slug(res['label'])}.png")
    plot_positions_all(results, figs / "positions_all.png")
    plot_summary(results, figs / "success_summary.png")
    plot_dataset_coverage(results, figs / "dataset_coverage.png")
    if args.loss:
        plot_loss([(label, Path(p)) for label, p in args.loss], figs / "loss_curves.png")

    (gen / "results_table.tex").write_text(latex_table(results))
    (gen / "axis_table.tex").write_text(latex_axis_table(results))
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    (gen / "results.json").write_text(json.dumps(clean, indent=2) + "\n")
    for r in clean:
        lo, hi = r["wilson95"]
        print(f"{r['label']:>12}: {r['successes']}/{r['runs']} success, 95% CI [{lo:.2f}, {hi:.2f}]; "
              f"inside {r['inside']['successes']}/{r['inside']['runs']}, outside {r['outside']['successes']}/{r['outside']['runs']}")
    print(f"figures -> {figs}\ntables  -> {gen}")


if __name__ == "__main__":
    main()
