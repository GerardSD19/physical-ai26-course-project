# Rollout logs

Evidence for the numbers in the report. Datasets and checkpoints are on the Hugging Face Hub (`hub_commits.txt` lists the
exact revisions); coverage stores are rebuilt with `bash group1/run.sh verify <N>` and `compare <N>`.

| File | Content |
|---|---|
| `act_it1.jsonl`, `act_it2.jsonl`, `act_it3.jsonl` | Reported result of each iteration: `scripts/rollout.py` on `eval/cup_stacking_eval.py`, 50 episodes, seed 42 |
| `act_it3_120k.jsonl` | The same for iteration 3 trained to 120,000 steps instead of 60,000 |
| `additional_rollouts.csv` | Other seeds, training lengths and action horizons, one row per episode, recorded with `tools/rollout_trace.py`. `grasp_offset_cm` is the horizontal distance between hand and blue cup when the gripper starts to close |
| `expert_map_course.csv`, `expert_map_reach.csv` | One row per attempt of the two scripted experts over the evaluation area, from `tools/expert_map.py` |

Successful episodes out of 50:

| Iteration | Training steps | Action horizon | Seed 42 (reported) | Seed 43 | Seed 44 |
|---|---|---|---|---|---|
| 1 | 60,000 | 100 | 1 | – | – |
| 2 | 60,000 | 100 | 19 | 22 | – |
| 2 | 60,000 | 50 | 32 | – | – |
| **3 (final)** | **60,000** | **100** | **49** | **48** | **46** |
| 3 | 60,000 | 50 | 41 | – | – |
| 3 | 40,000 | 100 | – | 43 | 42 |
| 3 | 120,000 | 100 | 40 | 38 | 44 |
