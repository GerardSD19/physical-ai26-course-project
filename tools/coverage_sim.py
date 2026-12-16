"""Estimate how many cup-stacking episodes a recording configuration needs to meet our specs.

Writes synthetic LeRobot-style datasets (metadata and Parquet only, no images) whose initial cup
positions and lighting are drawn the way the task's reset events draw them, then runs the real
verification store on them with the specs in my_specs/. No simulator or GPU needed.

    .venv-verify/bin/python tools/coverage_sim.py                 # sweep, both configurations
    .venv-verify/bin/python tools/coverage_sim.py --config wide --episodes 150 --keep out/sim

Assumes every recorded episode is a success (only successes are saved) and that success does not depend on
where the cups started, so it gives a lower bound on the number of attempts needed.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data_verification import ingest_dataset, verify_store
from data_verification.dataset import (
    LIGHTING_KEY_PREFIX,
    LIGHTING_NAMES,
    OBJECT_COLOR_KEY_PREFIX,
    OBJECT_COLOR_NAMES,
    OBJECT_POSITION_KEY_PREFIX,
    OBJECT_POSITION_NAMES,
)

REPO = Path(__file__).resolve().parents[1]
SPECS = [REPO / "my_specs" / n for n in ("object_pose.ttl", "image_augmentation.ttl", "object_property.ttl")]

# Nominal position (x, y) and offset ranges, as in the task configurations.
CONFIGS = {
    # packages/simulator/.../cup_stacking_env_cfg.py (course default)
    "default": {
        "blue_cup": ((8.95, 6.52), (-0.05, 0.05), (-0.05, 0.05)),
        "pink_cup": ((9.07, 6.43), (0.02, 0.05), (0.02, 0.05)),
        "intensity": (4500.0, 5500.0),
        "temperature": (5300.0, 5900.0),
        "color_weight": 0.01,
    },
    # packages/simulator/.../cup_stacking_wide_env_cfg.py (group 1, iteration 2) == eval/cup_stacking_eval.py
    "wide": {
        "blue_cup": ((8.90, 6.48), (-0.10, 0.10), (-0.10, 0.10)),
        "pink_cup": ((9.10, 6.48), (-0.10, 0.10), (-0.10, 0.10)),
        "intensity": (2500.0, 8000.0),
        "temperature": (3000.0, 6500.0),
        "color_weight": 0.5,
    },
}
MIN_DISTANCE = 0.11
COLORS = {"blue_cup": (0.1, 0.2, 0.9), "pink_cup": (0.9, 0.3, 0.7)}


def sample_episode(cfg: dict, rng: random.Random) -> dict:
    while True:  # randomize_objects_apart: resample until the cups are at least MIN_DISTANCE apart
        pos = {}
        for name in ("blue_cup", "pink_cup"):
            (x0, y0), (dx0, dx1), (dy0, dy1) = cfg[name]
            pos[name] = (x0 + rng.uniform(dx0, dx1), y0 + rng.uniform(dy0, dy1), 1.0)
        (bx, by, _), (px, py, _) = pos["blue_cup"], pos["pink_cup"]
        if ((bx - px) ** 2 + (by - py) ** 2) ** 0.5 >= MIN_DISTANCE:
            break
    by_color = rng.random() < cfg["color_weight"]
    task = (
        "pick up the blue object and place it on the pink object."
        if by_color
        else "pick up the blue cup and place it on the pink cup."
    )
    light = (rng.uniform(*cfg["intensity"]), rng.uniform(*cfg["temperature"]))
    return {"pos": pos, "light": light, "task": task}


def write_dataset(root: Path, episodes: list[dict]) -> Path:
    names = ("blue_cup", "pink_cup")
    features = {"observation.state": {"dtype": "float32", "shape": [9], "names": None}}
    for n in names:
        features[f"{OBJECT_POSITION_KEY_PREFIX}{n}"] = {"dtype": "float32", "shape": [3], "names": OBJECT_POSITION_NAMES}
        features[f"{OBJECT_COLOR_KEY_PREFIX}{n}"] = {"dtype": "float32", "shape": [3], "names": OBJECT_COLOR_NAMES}
    features[f"{LIGHTING_KEY_PREFIX}rect_light"] = {"dtype": "float32", "shape": [2], "names": LIGHTING_NAMES}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(
        json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "features": features})
    )
    tasks = sorted({e["task"] for e in episodes})
    pq.write_table(
        pa.table({"task_index": list(range(len(tasks))), "__index_level_0__": tasks}), root / "meta" / "tasks.parquet"
    )
    cols: dict[str, list] = {"episode_index": [], "frame_index": [], "task_index": []}
    cols.update({k: [] for k in features if k != "observation.state"})
    for i, e in enumerate(episodes):
        for frame in range(2):
            cols["episode_index"].append(i)
            cols["frame_index"].append(frame)
            cols["task_index"].append(tasks.index(e["task"]))
            for n in names:
                cols[f"{OBJECT_POSITION_KEY_PREFIX}{n}"].append(list(e["pos"][n]))
                cols[f"{OBJECT_COLOR_KEY_PREFIX}{n}"].append(list(COLORS[n]))
            cols[f"{LIGHTING_KEY_PREFIX}rect_light"].append(list(e["light"]))
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(cols), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def run(config: str, n: int, seed: int, workdir: Path):
    rng = random.Random(seed)
    episodes = [sample_episode(CONFIGS[config], rng) for _ in range(n)]
    ds = write_dataset(workdir / f"{config}_{n}_{seed}", episodes)
    store, _ = ingest_dataset(ds, workdir / "stores")
    return store, verify_store(store, SPECS)


def summarize(result) -> dict[str, bool]:
    for check in result.checks:
        if check.errors:
            raise SystemExit(f"spec {check.spec} has errors: {check.errors}")
    return {check.spec: check.passed for check in result.checks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=[*CONFIGS, "both"], default="both")
    ap.add_argument("--episodes", type=int, nargs="*", default=[50, 100, 150, 200, 300])
    ap.add_argument("--trials", type=int, default=10, help="random datasets per size")
    ap.add_argument("--keep", type=Path, help="keep the store of the first trial here and print its report")
    args = ap.parse_args()
    configs = list(CONFIGS) if args.config == "both" else [args.config]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if args.keep:
            from data_verification import format_check

            store, result = run(configs[0], args.episodes[0], 0, tmp)
            summarize(result)
            for check in result.checks:
                print(format_check(check))
            args.keep.mkdir(parents=True, exist_ok=True)
            shutil.copytree(Path(str(store.root)), args.keep / Path(str(store.root)).name, dirs_exist_ok=True)
            print(f"store copied to {args.keep / Path(str(store.root)).name}")
            return
        print(f"{'config':8} {'episodes':>8}  share of {args.trials} random datasets meeting each spec")
        for config in configs:
            for n in args.episodes:
                met: dict[str, int] = {}
                for t in range(args.trials):
                    _, result = run(config, n, t, tmp / f"t{t}")
                    for name, ok in summarize(result).items():
                        met[name] = met.get(name, 0) + bool(ok)
                cells = "  ".join(f"{k}: {v}/{args.trials}" for k, v in met.items())
                print(f"{config:8} {n:>8}  {cells}")


if __name__ == "__main__":
    main()
