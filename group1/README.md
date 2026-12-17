# Group 1: Cup Stacking (Entry Level)

Our fork of the [course repository](https://github.com/HCIS-lab/physical-ai26-course-project), task
`HCIS-CupStacking-SingleArm-v0`. Datasets and checkpoints are shared through the Hugging Face Hub, not here.

## Results

Rollout on `eval/cup_stacking_eval.py`, 50 episodes, seed 42. The policy (ACT) and its training settings are the same in
the three iterations; only the demonstrations change.

| Iteration | Recording configuration | Expert | Attempts / saved | Coverage specs met | Success |
|---|---|---|---|---|---|
| 1 | course default | course | 280 / 224 | 0 of 3 | 1/50 (2%) |
| 2 | wide (evaluation ranges) | course | 400 / 229 | 2 of 3 (two blue-cup cells missing) | 19/50 (38%) |
| 3 | wide (evaluation ranges) | corrected | 236 / 232 | 3 of 3 | 49/50 (98%) |

With two more seeds (new start conditions) the iteration 3 policy succeeds in 48/50 and 46/50, 143 of 150 in total. Logs and
additional rollouts are in [`results/`](../results/README.md).

## What we changed

| Path | Change |
|---|---|
| `my_specs/` | Coverage specs for the three axes, with the rationale in [`my_specs/README.md`](../my_specs/README.md) |
| `packages/simulator/.../tasks/cup_stacking/cup_stacking_env_cfg.py` | Randomization ranges moved to configuration fields (default values unchanged) |
| `packages/simulator/.../tasks/cup_stacking/cup_stacking_wide_env_cfg.py` | New recording variant `HCIS-CupStacking-Wide-SingleArm-v0`: cups, light and wording drawn over the evaluation's ranges |
| `packages/simulator/.../datagen/state_machine/cup_stacking.py` | `CupStackingStrictStateMachine`: saves only demonstrations that pass the evaluation's success check. `CupStackingReachStateMachine`: corrected expert of iteration 3, with longer phases and a higher release |
| `scripts/datagen/generate.py` | Registers the variant; `G1_STRICT_SUCCESS=1` turns the strict filter on, `G1_EXPERT=reach` selects the corrected expert |
| `tools/coverage_sim.py` | Estimates before recording how many episodes meet the specs |
| `tools/expert_map.py`, `tools/expert_figure.py` | Success of the scripted expert over the whole area, physics only (no cameras) |
| `tools/rollout_trace.py` | Rollout that also stores images and cup positions, and counts the failure modes |
| `tools/report_results.py`, `tools/config_figure.py` | Tables and figures of the report |
| `group1/run.sh` | One command per pipeline stage |
| `results/` | Rollout logs behind the numbers of the report |

The evaluation file, the rollout script and the rollout contract (robot, cameras, action space, control rate)
are the course's, unmodified.

## How to run

```bash
export HF_USER=<hugging-face-user>
bash group1/run.sh smoke 1     # simulator: 5 attempts
bash group1/run.sh record 1    # simulator: iteration 1 (2: wide ranges, 3: wide ranges and corrected expert)
bash group1/run.sh verify 1    # general environment
bash group1/run.sh train 1     # general environment
bash group1/run.sh rollout 1   # simulator: 50 episodes, seed 42
bash group1/run.sh compare 1   # general environment
```

All stages and settings are described at the top of `run.sh`.

### Recording in parallel

Keep one environment per simulator process: with `--num_envs 4`, every environment but the first gave degraded images. To
go faster, run several processes, each with its own dataset, seed and temporary file, and merge the parts. This is how our
datasets were recorded:

```bash
NUM_DEMOS=59 bash group1/run.sh record 3 --lerobot_dataset_repo_id $HF_USER/g1-cupstack-it3-part1 \
    --seed 1301 --dataset_file ./datasets/tmp_it3_1.hdf5     # parts 2 to 4: seeds 1302 to 1304
lerobot-edit-dataset --repo_id $HF_USER/g1-cupstack-it3 --operation.type merge \
    --operation.repo_ids "['$HF_USER/g1-cupstack-it3-part1', '$HF_USER/g1-cupstack-it3-part2', ...]"
```

Iterations 1 and 2 used 12 parts each, with seeds 1101 to 1112 and 1201 to 1212.
