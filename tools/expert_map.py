"""Where does the scripted expert succeed? Physics only (no cameras), many environments in parallel.

Runs in the simulator container. Draws the cups from the wide recording configuration (the evaluation's ranges),
runs one of the two experts and reports successes per 5 cm cell of the blue cup's start position. Without cameras
a few hundred attempts take minutes, so a gap in a dataset can be traced to the expert before recording more.

    python tools/expert_map.py --expert course --rounds 24 --out outputs/expert_map/course.csv --headless --device cuda
    python tools/expert_map.py --expert reach  --rounds 12 --out outputs/expert_map/reach.csv  --headless --device cuda

The CSV has one row per attempt: start positions, hand-to-cup offset when the gripper starts to close, how far the
cup was lifted, its final offset from the pink cup [cm], and success (the evaluation's check).
"""

import argparse
import csv
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--expert", choices=("course", "reach"), required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--rounds", type=int, default=12, help="attempts = rounds x num_envs")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(vars(args)).app

import gymnasium as gym  # noqa: E402
import simulator.tasks  # noqa: E402, F401
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from simulator.datagen.state_machine.cup_stacking import (  # noqa: E402
    CupStackingReachStateMachine,
    CupStackingStrictStateMachine,
)

TASK = "HCIS-CupStacking-Wide-SingleArm-v0"
X0, Y0, CELL, CELLS = 8.80, 6.38, 0.05, 4  # blue cup area of my_specs/object_pose.ttl
APPROACH, LIFT = 1, 3  # state-machine phases after which the hand and the cup are measured
COLUMNS = "blue_x blue_y pink_x pink_y close_xy_cm close_z_cm lift_cm end_dx_cm end_dy_cm end_dz_cm success".split()


def main() -> None:
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.use_teleop_device("keyboard")
    cfg.seed = args.seed
    cfg.scene.wrist = cfg.scene.front = None
    cfg.observations.policy.wrist = cfg.observations.policy.front = None
    cfg.terminations.time_out = cfg.terminations.success = None
    cfg.recorders = None
    env = gym.make(TASK, cfg=cfg).unwrapped
    sm = CupStackingReachStateMachine() if args.expert == "reach" else CupStackingStrictStateMachine()
    sm.setup(env)
    env.reset()
    sm.reset()

    origins, robot = env.scene.env_origins, env.scene["robot"]
    blue, pink = env.scene["blue_cup"], env.scene["pink_cup"]
    hits = [[[0, 0] for _ in range(CELLS)] for _ in range(CELLS)]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as file, torch.inference_mode():
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for round_index in range(args.rounds):
            start = close = lift = None
            while not sm.is_episode_done:
                phase = sm._event
                env.step(sm.get_action(env))
                cup = blue.data.root_pos_w - origins
                if start is None:
                    start = torch.cat([cup[:, :2], (pink.data.root_pos_w - origins)[:, :2]], dim=1).clone()
                    rest_z = None
                sm.advance()
                if sm._event != phase and phase == APPROACH:
                    offset = 100 * (robot.data.body_pos_w[:, sm._ee_body_idx] - blue.data.root_pos_w)
                    close = torch.stack([offset[:, :2].norm(dim=1), offset[:, 2]], dim=1)
                    rest_z = cup[:, 2].clone()  # the cup has settled on the table and is not lifted yet
                if sm._event != phase and phase == LIFT:
                    lift = 100 * (cup[:, 2] - rest_z).unsqueeze(1)
            end = 100 * (blue.data.root_pos_w - pink.data.root_pos_w)
            success = sm.success_mask(env)
            for row, ok in zip(torch.cat([start, close, lift, end], dim=1).tolist(), success.tolist()):
                writer.writerow([round(v, 3) for v in row] + [int(ok)])
                i, j = (min(max(int((row[k] - o) / CELL), 0), CELLS - 1) for k, o in ((0, X0), (1, Y0)))
                hits[j][i][0] += int(ok)
                hits[j][i][1] += 1
            file.flush()
            env.reset()
            sm.reset()
            done = sum(c[1] for r in hits for c in r)
            print(f"[expert_map] {args.expert} round {round_index + 1}/{args.rounds}: "
                  f"{sum(c[0] for r in hits for c in r)}/{done} succeeded", flush=True)
    print("successes / attempts per blue-cup cell (top row: farthest from the robot)")
    for row in reversed(hits):
        print("  " + "  ".join(f"{ok:3d}/{n:<3d}" for ok, n in row))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)
    os._exit(0)  # Isaac Sim can hang on shutdown
