# Group 1: Cup Stacking (Entry Level)

Our fork of the [course repository](https://github.com/HCIS-lab/physical-ai26-course-project), task
`HCIS-CupStacking-SingleArm-v0`. Datasets and checkpoints are shared through the Hugging Face Hub, not here.

## What we changed

| Path | Change |
|---|---|
| `my_specs/` | Coverage specs for the three axes, with the rationale in [`my_specs/README.md`](../my_specs/README.md) |
| `packages/simulator/.../tasks/cup_stacking/cup_stacking_env_cfg.py` | Randomization ranges moved to configuration fields (default values unchanged) |
| `packages/simulator/.../tasks/cup_stacking/cup_stacking_wide_env_cfg.py` | New recording variant `HCIS-CupStacking-Wide-SingleArm-v0`: cups, light and wording drawn over the evaluation's ranges |
| `packages/simulator/.../datagen/state_machine/cup_stacking.py` | `CupStackingStrictStateMachine`: saves only demonstrations that pass the evaluation's success check |
| `scripts/datagen/generate.py` | Registers the variant; `G1_STRICT_SUCCESS=1` turns the strict filter on |
| `tools/` | Coverage simulation before recording, result tables and figures |
| `group1/run.sh` | One command per pipeline stage |

The evaluation file, the rollout script and the rollout contract (robot, cameras, action space, control rate)
are the course's, unmodified.

## How to run

```bash
export HF_USER=<hugging-face-user>
bash group1/run.sh smoke 1     # simulator: 5 attempts
bash group1/run.sh record 1    # simulator: iteration 1, default ranges (record 2: wide ranges)
bash group1/run.sh verify 1    # general environment
bash group1/run.sh train 1     # general environment
bash group1/run.sh rollout 1   # simulator: 50 episodes, seed 42
bash group1/run.sh compare 1   # general environment
```

All stages and settings are described at the top of `run.sh`.
