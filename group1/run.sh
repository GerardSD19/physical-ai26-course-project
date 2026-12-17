#!/usr/bin/env bash
# Group 1 (Cup Stacking) pipeline: one command per stage, so GPU time on GlowsAI is spent running, not typing.
#
#   bash group1/run.sh <stage> <iteration> [extra args passed to the underlying command]
#
# Stages and where they run (see docs/getting_started.md §3.5):
#   smoke     simulator (container)  5 state-machine attempts, nothing uploaded
#   record    simulator (container)  state-machine demonstrations for the iteration
#   teleop    simulator (container)  keyboard demonstrations into a separate dataset (needs the VNC window)
#   upload    host, general env      push the iteration's dataset to the Hugging Face Hub
#   verify    host, general env      ingest the dataset and check it against my_specs/
#   pull-data    training instance   download the iteration's dataset from the Hub
#   train        training instance   train ACT on the iteration's dataset (general env; pushes the final checkpoint)
#   pull-policy  host, general env   download the iteration's checkpoint from the Hub before rollout
#   rollout   simulator (container)  evaluate the iteration's checkpoint on eval/cup_stacking_eval.py
#   compare   host, general env      compare the iteration's rollout log with the dataset (or pass the log path)
#   save      host, general env      copy the rollout log, store and Hub commit hashes to results/ (the store copy is git-ignored)
#
# Iterations:
#   1  baseline: course default recording config (HCIS-CupStacking-SingleArm-v0)
#   2  coverage: eval-wide recording config (HCIS-CupStacking-Wide-SingleArm-v0), see my_specs/README.md
#   3  expert: same config as 2, recorded with the expert that also reaches the far corner (G1_EXPERT=reach)
#
# Tunables (environment variables): NUM_DEMOS, TELEOP_DEMOS, NUM_ENVS, ROLLOUT_ENVS, STEP_HZ, SEED, STEPS, BATCH, EVAL_ROUNDS, HEADLESS, POLICY.
# HF_PRIVATE=1 (default) creates the Hub repositories as private; make them public before submitting the report.
# G1_STRICT_SUCCESS=1 (default) saves only demonstrations that pass the evaluation's success check
# (see CupStackingStrictStateMachine); set it to 0 to use the course state machine's looser check.
set -euo pipefail
cd "$(dirname "$0")/.."

stage=${1:?usage: run.sh <stage> <iteration>}
it=${2:?usage: run.sh <stage> <iteration>}
shift 2

: "${HF_USER:?export HF_USER=<your-huggingface-username> first (in every new shell, also inside the container)}"

case "$it" in
  1) TASK=HCIS-CupStacking-SingleArm-v0;      DEFAULT_DEMOS=280 ;;
  2) TASK=HCIS-CupStacking-Wide-SingleArm-v0; DEFAULT_DEMOS=400 ;;
  3) TASK=HCIS-CupStacking-Wide-SingleArm-v0; DEFAULT_DEMOS=236; export G1_EXPERT=${G1_EXPERT:-reach} ;;
  *) echo "unknown iteration $it (use 1, 2 or 3)" >&2; exit 2 ;;
esac

POLICY=${POLICY:-act}
REPO=g1-cupstack-it${it}                    # dataset repo name
DATASET=${HF_USER}/${REPO}
JOB=g1_${POLICY}_it${it}                    # training run name
POLICY_REPO=${HF_USER}/g1-cupstack-${POLICY}-it${it}
SPECS=(my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl)

NUM_DEMOS=${NUM_DEMOS:-$DEFAULT_DEMOS}      # attempts; only successes are saved
NUM_ENVS=${NUM_ENVS:-1}                       # keep 1: several environments per process degrade the images
STEP_HZ=${STEP_HZ:-60}                      # wall-clock pacing only; recorded frames are 60 fps regardless
export G1_STRICT_SUCCESS=${G1_STRICT_SUCCESS:-1}
SEED=${SEED:-$((1000 + it))}                # fixed per iteration so recording is reproducible
STEPS=${STEPS:-60000}
BATCH=${BATCH:-8}
EVAL_ROUNDS=${EVAL_ROUNDS:-50}
ROLLOUT_ENVS=${ROLLOUT_ENVS:-1}             # parallel rollout episodes; the seed fixes the test episodes either way
HF_PRIVATE=${HF_PRIVATE:-1}
ROLLOUT_LOG=outputs/rollout_g1/${POLICY}_it${it}.jsonl
HEADLESS=${HEADLESS:-1}                     # rollout only: HEADLESS=0 opens the Isaac Sim window (VNC) for screenshots

log() { printf '\n== %s ==\n' "$*"; }

case "$stage" in
  smoke)
    log "smoke test: $TASK, 5 attempts"
    python scripts/datagen/generate.py --task "$TASK" --num_demos 5 --num_envs 1 --step_hz "$STEP_HZ" \
      --device cuda --enable_cameras --headless \
      --record --use_lerobot_recorder --lerobot_dataset_repo_id "${HF_USER}/g1-smoke-it${it}-$(date +%H%M%S)" "$@"
    ;;
  record)
    resume=()
    [ -d "datasets/${DATASET}" ] && { echo "datasets/${DATASET} exists: appending (--resume)"; resume=(--resume); }
    log "record $DATASET: $TASK, $NUM_DEMOS attempts in total (resumed ones included), $NUM_ENVS env(s), seed $SEED, strict=$G1_STRICT_SUCCESS"
    python scripts/datagen/generate.py --task "$TASK" --num_demos "$NUM_DEMOS" --num_envs "$NUM_ENVS" --seed "$SEED" --step_hz "$STEP_HZ" \
      --device cuda --enable_cameras --headless \
      --record --use_lerobot_recorder --lerobot_dataset_repo_id "$DATASET" "${resume[@]}" "$@"
    ;;
  teleop)
    log "keyboard teleoperation into ${DATASET}-teleop ($TASK)"
    python scripts/teleop.py --task "$TASK" --teleop_device keyboard \
      --device cuda --enable_cameras \
      --record --use_lerobot_recorder --lerobot_dataset_repo_id "${DATASET}-teleop" --num_demos "${TELEOP_DEMOS:-10}" "$@"
    ;;
  upload)
    log "upload datasets/${DATASET} -> hf://datasets/${DATASET}"
    private=()
    [ "$HF_PRIVATE" = 1 ] && private=(--private)
    hf upload "$DATASET" "datasets/${DATASET}" --repo-type dataset "${private[@]}" "$@"
    ;;
  pull-data)
    log "download hf://datasets/${DATASET} -> datasets/${DATASET}"
    hf download "$DATASET" --repo-type dataset --local-dir "datasets/${DATASET}" "$@"
    ;;
  pull-policy)
    log "download hf://${POLICY_REPO} -> checkpoints/$(basename "$POLICY_REPO")"
    hf download "$POLICY_REPO" --repo-type model --local-dir "checkpoints/$(basename "$POLICY_REPO")" "$@"
    ;;
  verify)
    log "ingest + verify $DATASET"
    uv run python scripts/store.py ingest --dataset "datasets/${DATASET}"
    uv run python scripts/store.py verify --store "stores/${REPO}" --spec "${SPECS[@]}" "$@" || true
    uv run python scripts/store.py explore --store "stores/${REPO}"
    echo "figures: stores/${REPO}/figures/"
    ;;
  train)
    extra=()
    [ "$POLICY" = act ] && extra=(--policy.chunk_size=100 --policy.n_action_steps=100)
    private=()
    [ "$HF_PRIVATE" = 1 ] && private=(--policy.private=true)
    [ -d "datasets/${DATASET}" ] || { echo "datasets/${DATASET} is missing: run 'run.sh pull-data $it' first" >&2; exit 1; }
    log "train $POLICY on $DATASET for $STEPS steps -> outputs/train/$JOB"
    lerobot-train \
      --dataset.repo_id="$DATASET" --dataset.root="datasets/${DATASET}" \
      --policy.type="$POLICY" --policy.device=cuda "${extra[@]}" \
      --policy.repo_id="$POLICY_REPO" "${private[@]}" \
      --steps="$STEPS" --save_freq=20000 --batch_size="$BATCH" \
      --output_dir="outputs/train/$JOB" --job_name="$JOB" --wandb.enable=true "$@"
    ;;
  rollout)
    ckpt=outputs/train/$JOB/checkpoints/last/pretrained_model
    [ -d "$ckpt" ] || ckpt=checkpoints/$(basename "$POLICY_REPO")   # run.sh pull-policy
    [ -d "$ckpt" ] || { echo "no checkpoint: run 'run.sh pull-policy $it' on the host first" >&2; exit 1; }
    log "rollout $ckpt on eval/cup_stacking_eval.py, $EVAL_ROUNDS episodes, seed 42"
    headless=()
    [ "$HEADLESS" = 1 ] && headless=(--headless)
    python scripts/rollout.py --task=eval/cup_stacking_eval.py \
      --policy_type="lerobot-${POLICY}" --policy_checkpoint_path="$ckpt" \
      --device=cuda --enable_cameras "${headless[@]}" --eval_rounds="$EVAL_ROUNDS" --seed=42 --num_envs="$ROLLOUT_ENVS" "$@"
    latest=$(ls -t outputs/rollout/*.jsonl | head -1)
    if [ "$EVAL_ROUNDS" -ge 50 ]; then     # short runs (screenshots) never replace the reported log
      mkdir -p "$(dirname "$ROLLOUT_LOG")" && cp "$latest" "$ROLLOUT_LOG"
      echo "rollout log: $latest (copied to $ROLLOUT_LOG)"
    else
      echo "rollout log: $latest (short run, not the reported one)"
    fi
    ;;
  compare)
    rlog=${1:-$ROLLOUT_LOG}
    [ -f "$rlog" ] || { echo "$rlog not found: run 'run.sh rollout $it' first" >&2; exit 1; }
    log "compare $rlog with stores/${REPO}"
    uv run python scripts/store.py compare --store "stores/${REPO}" --spec "${SPECS[@]}" --rollout-log "$rlog"
    ;;
  save)
    log "results of iteration $it -> results/"
    mkdir -p results/stores
    [ -f "$ROLLOUT_LOG" ] && cp "$ROLLOUT_LOG" results/
    [ -d "stores/${REPO}" ] && rm -rf "results/stores/${REPO}" && cp -r "stores/${REPO}" results/stores/
    python - "$DATASET" "$POLICY_REPO" <<'PY' | tee "results/hub_commits_${POLICY}_it${it}.txt"
import sys
from huggingface_hub import HfApi
for repo, kind in ((sys.argv[1], "dataset"), (sys.argv[2], "model")):
    try:
        print(kind, repo, HfApi().repo_info(repo, repo_type=kind).sha)
    except Exception as error:
        print(kind, repo, f"not available ({type(error).__name__})")
PY
    ;;
  *)
    echo "unknown stage $stage" >&2; exit 2 ;;
esac
