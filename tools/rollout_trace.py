"""scripts/rollout.py with a recorder, to watch the episodes that fail and say how they fail.

Runs the unmodified evaluation loop of scripts/rollout.py (its source is loaded and five hooks are inserted) and takes
the same arguments. Its log goes to outputs/trace/ instead of outputs/rollout/, so a traced run never replaces a
reported one. Per episode (environment 0) it writes $TRACE_DIR/epNN_<status>.npz with

    frames  front and wrist camera side by side, every 12th step, one third of the resolution
    trace   per step: hand xyz, blue cup xyz, pink cup xyz [m], finger position [m]

    TRACE_DIR=outputs/trace/it2 python tools/rollout_trace.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
        --policy_checkpoint_path=<checkpoint> --device=cuda --enable_cameras --headless --eval_rounds=50 --seed=42

TRACE_EPISODES=30,30,30 (with --eval_rounds=3) runs those episodes of the seed's fixed sequence instead of the first ones,
to repeat a single start condition. TRACE_VIDEO=1 also writes each episode as a full-resolution 30 fps .mp4.

    python tools/rollout_trace.py --summary outputs/trace/it2     # no simulator: counts the failure modes
    python tools/rollout_trace.py --figure out.png "Iteration 2" outputs/trace/it2 "Iteration 3" outputs/trace/it3a,outputs/trace/it3b
"""

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LIFTED = 0.03  # [m] above its rest height
CLOSING = 0.036  # [m] finger position below which the gripper is closing (0.04 = open)
SETTLED = 60  # steps until the cups have dropped onto the table


class Recorder:
    def __init__(self, folder: str) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.frames, self.trace = [], []
        self.video = None
        self.episodes = [int(e) for e in os.environ.get("TRACE_EPISODES", "").split(",") if e]

    def episode(self, run: int) -> int:
        """Episode of the fixed sequence that the given run uses."""
        return self.episodes[run % len(self.episodes)] if self.episodes else run

    def step(self, env, observations, finished: bool) -> None:
        import torch

        if finished:  # the environment has already been reset
            return
        scene, robot = env.scene, env.scene["robot"]
        origin = scene.env_origins[0]
        hand = robot.data.body_pos_w[0, robot.body_names.index("panda_hand")] - origin
        cups = [scene[name].data.root_pos_w[0] - origin for name in ("blue_cup", "pink_cup")]
        if len(self.trace) % 12 == 0:
            views = [observations["policy"][name][0][::3, ::3, :3] for name in ("front", "wrist")]
            self.frames.append(torch.cat(views, 1).cpu().numpy().astype("uint8"))
        if os.environ.get("TRACE_VIDEO") == "1" and len(self.trace) % 2 == 0:
            views = [observations["policy"][name][0][..., :3] for name in ("front", "wrist")]
            self.write_video(torch.cat(views, 1).cpu().numpy().astype("uint8"))
        self.trace.append(torch.cat([hand, *cups, robot.data.joint_pos[0, -1:]]).cpu().numpy())

    def write_video(self, image: np.ndarray) -> None:
        import av

        if self.video is None:
            self.video = av.open(str(self.folder / "current.mp4"), "w")
            stream = self.video.add_stream("libx264", rate=30, options={"crf": "18"})
            stream.height, stream.width, stream.pix_fmt = *image.shape[:2], "yuv420p"
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        self.video.mux(self.video.streams.video[0].encode(frame))

    def end(self, run: int, status: str) -> None:
        name = f"ep{self.episode(run):02d}" + (f"_run{run}" if self.episodes else "")
        np.savez_compressed(self.folder / f"{name}_{status}.npz",
                            frames=np.stack(self.frames), trace=np.stack(self.trace))
        if self.video is not None:
            self.video.mux(self.video.streams.video[0].encode())
            self.video.close()
            self.video = None
            (self.folder / "current.mp4").rename(self.folder / f"{name}_{status}.mp4")
        self.frames, self.trace = [], []


def failure_mode(trace: np.ndarray) -> str:
    """'never lifted' or 'lifted, not stacked' for a failed episode."""
    height = trace[:, 5] - np.median(trace[20:SETTLED, 5])
    return "lifted, not stacked" if (height[SETTLED:] > LIFTED).any() else "never lifted"


def grasp_offset(trace: np.ndarray) -> float:
    """Horizontal distance [cm] between hand and blue cup when the gripper first starts to close."""
    finger = trace[:, 9]
    closing = np.where((finger[SETTLED:] < CLOSING) & (finger[SETTLED - 1:-1] >= CLOSING))[0] + SETTLED
    return 100 * float(np.hypot(*(trace[closing[0], :2] - trace[closing[0], 3:5]))) if len(closing) else float("nan")


def load(folders: str) -> tuple[np.ndarray, np.ndarray]:
    files = [f for folder in folders.split(",") for f in sorted(Path(folder).glob("ep*.npz"))]
    return (np.array([grasp_offset(np.load(f)["trace"]) for f in files]),
            np.array([f.stem.endswith("_succeeded") for f in files]))


def figure(out: str, panels: list[tuple[str, str]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = np.arange(0, 4.01, 0.25)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.7), sharey=True, squeeze=False)
    for ax, (label, folders) in zip(axes[0], panels):
        offset, ok = load(folders)
        shown = np.minimum(offset, bins[-1] - 0.01)  # the last bar collects everything beyond the axis
        ax.hist([shown[ok], shown[~ok]], bins=bins, stacked=True, color=["tab:green", "tab:red"], edgecolor="white",
                linewidth=0.6, label=["success", "failure"])
        ax.set_title(f"{label}: {ok.sum()}/{len(ok)}", fontsize=10)
        ax.set_xlabel("hand-cup offset when the gripper closes [cm]", fontsize=8)
        ax.set_xticks(range(5), ["0", "1", "2", "3", "4+"])
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("episodes", fontsize=9)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def summary(folder: str) -> None:
    files = sorted(Path(folder).glob("ep*.npz"))
    failed = [f for f in files if f.stem.endswith("_failed")]
    modes: dict[str, list[str]] = {}
    for f in failed:
        modes.setdefault(failure_mode(np.load(f)["trace"]), []).append(f.stem[2:4])
    print(f"{folder}: {len(files)} episodes, {len(failed)} failed")
    for mode, episodes in modes.items():
        print(f"  {mode}: {len(episodes)}  (episodes {', '.join(episodes)})")
    offset, ok = load(folder)
    for low, high in ((0, 1), (1, 1.5), (1.5, np.inf)):
        inside = (offset >= low) & (offset < high)
        print(f"  grasp offset {low}-{high} cm: {ok[inside].sum()}/{inside.sum()} succeeded")


def hooked_source() -> str:
    source = (REPO / "scripts" / "rollout.py").read_text()
    for old, new in (
        ('os.path.join("outputs", "rollout"', 'os.path.join("outputs", "trace"'),
        ("def main():\n", "from tools_rollout_trace import RECORDER\n\n\ndef main():\n"),
        ("                newly_done = (reset_terminated",
         "                RECORDER.step(env, obs_dict, bool((reset_terminated | reset_time_outs)[0]))\n"
         "                newly_done = (reset_terminated"),
        ("= [episode_start + env_id for", "= [RECORDER.episode(episode_start) + env_id for"),
        ("        rollout_log.flush()\n", "        rollout_log.flush()\n        RECORDER.end(episodes_done, status)\n"),
    ):
        if source.count(old) != 1:
            raise SystemExit(f"scripts/rollout.py changed: {old!r} found {source.count(old)} times")
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        for folder in sys.argv[2:]:
            summary(folder)
    elif sys.argv[1:2] == ["--figure"]:
        figure(sys.argv[2], list(zip(sys.argv[3::2], sys.argv[4::2])))
    else:
        import types

        module = types.ModuleType("tools_rollout_trace")
        module.RECORDER = Recorder(os.environ["TRACE_DIR"])
        sys.modules["tools_rollout_trace"] = module
        script = str(REPO / "scripts" / "rollout.py")
        sys.argv[0] = script
        exec(compile(hooked_source(), script, "exec"), {"__name__": "__main__", "__file__": script})
