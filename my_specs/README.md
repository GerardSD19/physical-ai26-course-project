# Group 1 specs (Cup Stacking)

Coverage requirements used to verify our datasets (`scripts/store.py verify`) and to compare them with
rollouts (`scripts/store.py compare`). All three axes are checked.

```bash
uv run python scripts/store.py verify --store stores/<repo_name> \
    --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
```

## Values and rationale

The requirement is **"the dataset covers the public evaluation distribution"** (`eval/cup_stacking_eval.py`).
There is no leaderboard in our offering, so the public evaluation file is the test we report.

| Axis | Spec | Values | Why |
|---|---|---|---|
| Object Poses (VB-POSE) | `object_pose.ttl` | blue cup x 8.80–9.00, y 6.38–6.58; pink cup x 9.00–9.20, y 6.38–6.58; 4 × 4 cells (5 cm × 5 cm); ≥ 3 episodes per cell | The eval file places each cup ±0.10 m around (8.90, 6.48) and (9.10, 6.48). 5 cm is about the cup radius: a shift of one cell changes the grasp approach visibly. 3 episodes per cell asks for repeated examples everywhere, not a single lucky one. |
| Image Augmentations (V-AUG) | `image_augmentation.ttl` | intensity 2500–8000, colour temperature 3000–6500 K; 3 × 3 bins; ≥ 3 episodes per bin | Exactly the eval file's light ranges. Three bins per dimension separate dim / normal / bright and warm / neutral / cool images. |
| Object Properties (S-PROP) | `object_property.ttl` | ≥ 20 episodes per phrase ("blue cup", "blue object", "pink cup", "pink object") | The eval uses name and colour wording 50/50. ACT and Diffusion Policy ignore the text, so this axis matters only for language-conditioned policies; we check it anyway because it is free. |

## Expected result (before recording)

`tools/coverage_sim.py` draws synthetic datasets the way the task's reset events draw positions and light,
and runs the real verifier on them with these specs (5 random datasets per size):

| Recording config | Episodes | object_pose met | image_augmentation met | object_property met |
|---|---|---|---|---|
| default (`HCIS-CupStacking-SingleArm-v0`) | 50–200 | 0/5 | 0/5 | 0/5 |
| wide (`HCIS-CupStacking-Wide-SingleArm-v0`) | 100 | 0/5 | 5/5 | 5/5 |
| wide | 150 | 3/5 | 5/5 | 5/5 |
| wide | 200 | 5/5 | 5/5 | 5/5 |

- The default recording ranges can never meet the spec: they cover a few centimetres of each cup's range
  and a narrow light band. That is iteration 1, the baseline.
- With the wide ranges, about **200 successful episodes** meet every spec. Cells next to the other cup
  (blue cup right edge, pink cup left edge) fill slowest, because the cups must start at least 11 cm apart.
- This assumes the state machine succeeds equally often everywhere. If it fails more in some cells,
  `verify` shows them.

## Measured result

| Dataset | Episodes | Blue cup cells | Pink cup cells | Light bins | Phrases (≥ 20) |
|---|---|---|---|---|---|
| iteration 1 (default) | 224 | 6/16 | 3/16 | 2/9 | 2/4 |
| iteration 2 (wide) | 229 | 14/16 | 16/16 | 9/9 | 4/4 |
| iteration 3 (wide, corrected expert) | 232 | 16/16 | 16/16 | 9/9 | 4/4 |

The assumption above was wrong: the course's state machine almost never succeeds in the two far-left blue-cup cells (0 of 61
attempts with `tools/expert_map.py`; 0 and 2 saved episodes in iteration 2), so more attempts would hardly fill them. We corrected the state machine instead (iteration 3).
