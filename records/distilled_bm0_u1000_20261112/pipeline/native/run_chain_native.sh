#!/usr/bin/env bash
# The bm0 chain on the NATIVE simulator (Isaac Lab on Spark's GPU), stage by stage as run_chain.sh runs
# it on the surrogate:
#   0. admission  standing diagnostics (1 and 128 robots) of this source on the canonical simulator,
#                 then the standing admission every later pack binds (this branch changes physics files)
#   1. collect    the start policy's actor inputs under four fitted axes (no delay), seeds 20261011-14,
#                 then predictor B fitted on them on Spark's CPU (scripts/delay_predictor.py, unchanged)
#   2. pfit1      2000 PPO updates from the start with predictor B in front (2 controls), all five axes,
#                 anchor 0.006, seed 20261110, in chunks of PFIT_CHUNK updates
#   3. bm0        1000 DAgger updates distilling "B + pfit1" into one actor, nylon + 0.75 kg body
#   4. judge      main's walking-requirements judge (stage2_flat) on bm0 u1000: standard and nylon body,
#                 fitted axes off and on, seed 20261110 (native evaluation requires the checkpoint's
#                 training seed; each case still draws its own fitted values)
#   5. record     OUT/chain_record.txt: commit, every hash, the judge passes
#
# Runs ON SPARK, from a clean checkout of this branch with a uv environment (uv sync), because it writes
# the packs in the run tree and launches them there. Nothing of anyone else's is paused or stopped: a
# stage launches only at GPU utilization <= GATE percent and waits otherwise; a lost GPU-lock race
# re-queues.
#
# Usage: bash run_chain_native.sh NAME [--smoke] [--from STAGE]
#   NAME     a fresh name; packs are $R/NAME_<stage>, the driver's own files are $HOME/NAME
#   --smoke  toy sizes: one collection of 2 updates, a 1-epoch predictor, 2 pfit1 and 2 bm0 updates,
#            one judge run (fitted axes on, nylon body). Its numbers mean nothing.
#   --from   admission (default) | collect | predictor | pfit1 | bm0 | judge: reuse the finished
#            earlier stages of the same NAME (each stage leaves $HOME/NAME/<stage>.done)
# Environment: START (default the native v70 u1200), GATE (75), PFIT_CHUNK (1000),
#   BASE_INPUTS (the canonical input declaration the standing runs use, default
#   $HOME/base_inputs_005.json), COLLECT_UPDATES (14: about the surrogate collection's rows per seed),
#   ADMISSION (a finished standing admission folder of this same commit, e.g. the smoke's
#   $R/<smoke NAME>_admission: the chain then binds it and skips stage 0).
set -euo pipefail

usage() { sed -n '2,31p' "$0"; exit 2; }
[[ $# -ge 1 ]] || usage
NAME=$1; shift
SMOKE=0; FROM=admission
while [[ $# -gt 0 ]]; do
  case $1 in
    --smoke) SMOKE=1; shift ;;
    --from) FROM=${2:?}; shift 2 ;;
    *) usage ;;
  esac
done
STAGES=(admission collect predictor pfit1 bm0 judge)
[[ " ${STAGES[*]} " == *" $FROM "* ]] || { echo "unknown stage $FROM"; exit 2; }

R=/srv/cupi/hexapod/runs/julian
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
S=$REPO/records/distilled_bm0_u1000_20261112/scripts
OUT=$HOME/$NAME
START=${START:-$R/dest_v70_odom_u2000_seed20261011_20261107_001/run/standing/checkpoint_update001200.pt}
GATE=${GATE:-75}
PFIT_CHUNK=${PFIT_CHUNK:-1000}
BASE_INPUTS=${BASE_INPUTS:-$HOME/base_inputs_005.json}
COLLECT_UPDATES=${COLLECT_UPDATES:-14}
mkdir -p "$OUT"
LOG=$OUT/chain.log
cd "$REPO"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { say "STOPPED: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
reached() {  # STAGE: true when --from starts at or before it
  local s; for s in "${STAGES[@]}"; do [[ $s == "$FROM" ]] && return 0; [[ $s == "$1" ]] && return 1; done
}
done_mark() { echo "$2" > "$OUT/$1.done"; say "$1 done: $2"; }
need_done() { [[ -f $OUT/$1.done ]] || die "--from needs the finished $1 stage ($OUT/$1.done)"; }

[[ -z $(git status --porcelain -- src records) ]] || die "the checkout has uncommitted changes; pack a committed tree"
COMMIT=$(git rev-parse HEAD)

if [[ $SMOKE == 1 ]]; then
  SEEDS=(20261011); COLLECT_UPDATES=2; EPOCHS=1; FOLDS=2; PFIT_UPDATES=2; PFIT_CHUNK=2; BM0_UPDATES=2
  JUDGES=("own_fitted_20261110")
else
  SEEDS=(20261011 20261012 20261013 20261014); EPOCHS=120; FOLDS=5; PFIT_UPDATES=2000; BM0_UPDATES=1000
  # Native evaluation binds the checkpoint's training seed (contracts/release.py COMPATIBILITY_KEYS),
  # so the surrogate judge's second test seed, 20261111, has no native counterpart here.
  JUDGES=("standard_canonical_20261110" "own_canonical_20261110" "standard_fitted_20261110"
          "own_fitted_20261110")
fi

# The bm0 recipe (run_chain.sh TRAIN_ARGS), as the native v70 run declared it; destination_v70 brings
# the terrain_v2_odom inputs and the speed_v1 gait clock.
LEARNER=(--experiment destination_v70 --recipe none --action-mean tanh --observation-normalization none
  --observation-scaling fixed --command-segments bootstrap --learning-rate-max 0.0001 --action-std 0.05
  --action-std-final 0.05 --gait-clock 60 --action-smoothing mean2 --velocity-noise 0.5 --steps-per-env 36)
TRAIN=(--mode train --num-envs 128 "${LEARNER[@]}" --episode-seconds 32.0 --initialize-rate checkpoint
  --allocation-profile flat_pilot_v1 --max-wall-seconds 21600)
AXES4=(--randomize "kd_scale=(0.13, 0.37)" --randomize "friction_scale=(0.45, 0.6)"
  --randomize "joint_friction_nm=((0.0335, 0.0622), (0.1387, 0.2576), (0.018, 0.0335))"
  --randomize "armature_kg_m2=((0.0, 0.0001), (0.0, 0.00058), (0.0, 0.00049))")
AXES5=(--randomize "action_delay_controls=(1, 2)" "${AXES4[@]}")

prep() {  # PACK [prepare arguments ...]: write the pack in the run tree
  local N=$1; shift
  [[ ! -e $R/$N ]] || die "$R/$N exists; pick a fresh NAME"
  uv run --no-sync python -m locomotion.spark.prepare --output "$R/$N" --remote-root "$R/$N" "$@" \
    > "$OUT/$N.prepare.json" 2>> "$LOG" || die "prepare $N failed"
  printf '%s\0' "$@" > "$OUT/$N.args"  # for a fresh pack after a failed Isaac start
}

started() {  # PACK: true once the native app reported ready (the run got past Isaac's start)
  grep -q REFERENCE_SCREEN_APP_READY "$R/$1/run/logs/standing.log" 2>/dev/null
}

launch() {  # PACK TIMEOUT_SECONDS: queue at the gate, approve, launch; re-queue on a lost lock race
  local N=$1 TO=$2 U X B attempt starts=0 args
  for attempt in 1 2 3 4 5 6 7 8 9; do
    while true; do
      U=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
      [[ $U -le $GATE ]] && break
      echo "queue[$N]: gpu ${U}% $(date '+%m-%d %H:%M')" >> "$LOG"; sleep 300
    done
    (cd "$R/$N/source" && python3 -m locomotion.spark.pack approve --output "$R/$N" > /dev/null)
    setfacl -R -m u:1000:rX "$R/$N" && setfacl -R -m d:u:1000:rwX "$R/$N"
    B=$(sha "$R/$N/binding.json")
    say "launch $N (binding $B, gpu ${U}%, attempt $attempt)"
    set +e
    (cd "$R/$N/source" && PYTHONDONTWRITEBYTECODE=1 timeout -s KILL "$TO" \
      python3 -m locomotion.spark.launch --bindings ../binding.json --bindings-sha256 "$B") \
      > "$OUT/${N}_launch.log" 2>&1
    X=$?
    set -e
    if [[ $X == 0 ]]; then say "$N exit 0"; return 0; fi
    if grep -q BlockingIOError "$OUT/${N}_launch.log"; then
      say "$N lost the GPU lock race; back to the queue"; sleep 300; continue
    fi
    if ! started "$N" && [[ $starts -lt 3 ]]; then
      # Isaac Sim itself failed to start (a kit crash or no AppReady in 90 s, seen once each on
      # 2026-12-01); keep the attempt and launch a fresh pack with the same arguments.
      starts=$((starts + 1))
      say "$N failed at Isaac's start (exit $X); kept as ${N}_start$starts, retrying"
      mv "$R/$N" "$R/${N}_start$starts"
      mv "$OUT/${N}_launch.log" "$OUT/${N}_start${starts}_launch.log"
      mv "$OUT/$N.prepare.json" "$OUT/${N}_start${starts}.prepare.json"
      mapfile -d '' args < "$OUT/$N.args"
      prep "$N" "${args[@]}"
      sleep 60; continue
    fi
    grep -iE "error|refus|differ|abort|traceback|fatal|KeyError" "$OUT/${N}_launch.log" | head -20 >> "$LOG" || true
    die "$N failed (exit $X; $OUT/${N}_launch.log)"
  done
  die "$N did not launch in nine attempts"
}

run_dir() { echo "$R/$1/run/standing"; }
status() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$(run_dir "$1")/state.json"; }
stage_in() {  # DIR CHECKPOINT [PREDICTOR]: a read-only staging folder the next pack mounts at /checkpoint
  local D=$1 C=$2 P=${3:-}
  [[ ! -e $D ]] || die "$D exists"
  mkdir -p "$D"
  cp "$C" "${C%.pt}.json" "$D/"
  [[ -z $P ]] || cp "$P" "$D/predictor.pt"
  # The launcher's container (UID 1000) reads the mount; nothing writes it after this.
  setfacl -R -m u:1000:rX "$D"
  chmod -R a-w "$D"
}
start_args() {  # CHECKPOINT: the three --initialize-from arguments
  echo "--initialize-from $1 --initialize-from-sha $(sha "$1") --initialize-from-declaration-sha $(sha "${1%.pt}.json")"
}

say "native chain $NAME: from $FROM, smoke $SMOKE, commit $COMMIT, start $START ($(sha "$START"))"

# ---- 0. standing admission of this source on the canonical simulator
ADMISSION_GIVEN=${ADMISSION:-}
ADMISSION=${ADMISSION:-$R/${NAME}_admission}
if [[ -n $ADMISSION_GIVEN ]]; then
  # Another run of this commit admitted it; its standing runs bind the same physics source files.
  [[ -f $ADMISSION/candidate/inputs.json ]] || die "no $ADMISSION/candidate/inputs.json"
  say "0. admission: binding $ADMISSION ($(sha "$ADMISSION/candidate/inputs.json"))"
elif reached admission; then
  [[ -f $BASE_INPUTS ]] || die "no $BASE_INPUTS"
  for n in 1 128; do
    prep "${NAME}_standing$n" --mode diagnostic --num-envs $n --inputs "$BASE_INPUTS"
    launch "${NAME}_standing$n" 3000
    grep -q '"all_pass": true' "$(run_dir "${NAME}_standing$n")/standing/standing_report.json" \
      || die "standing$n did not pass"
  done
  mkdir -p "$ADMISSION" && cp "$BASE_INPUTS" "$ADMISSION/base_inputs.json"
  ONE=$R/${NAME}_standing1; BATCH=$R/${NAME}_standing128
  (cd /home/orionh/IsaacLab && timeout -s KILL 1800 docker compose --env-file docker/.env.base \
    -f docker/docker-compose.yaml --profile base run --rm --no-deps --name "hexapod-admission-$NAME" \
    -w /src -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/src \
    -v "$ONE/source:/src:ro" -v "$ONE/run/standing:$ONE/run/standing:ro" \
    -v "$BATCH/run/standing:$BATCH/run/standing:ro" -v "$ADMISSION:$ADMISSION" \
    --entrypoint /workspace/isaaclab/_isaac_sim/python.sh isaac-lab-base -m locomotion.evaluation.admission \
    --one "$ONE/run/standing" --batch "$BATCH/run/standing" --output "$ADMISSION/candidate" \
    --inputs "$ADMISSION/base_inputs.json") > "$OUT/admission.log" 2>&1 || die "admission failed ($OUT/admission.log)"
  [[ -f $ADMISSION/candidate/inputs.json ]] || die "no admission inputs"
  done_mark admission "$(sha "$ADMISSION/candidate/inputs.json")"
else
  need_done admission
fi
INPUTS=$ADMISSION/candidate/inputs.json

# ---- 1. collect the start policy's inputs under the four fitted axes, then fit predictor B
STARTS=$R/${NAME}_start
PRED_DIR=$OUT/predictor
if reached collect; then
  stage_in "$STARTS" "$START"
  STAGED=$STARTS/$(basename "$START")
  PARTS=()
  for seed in "${SEEDS[@]}"; do
    N=${NAME}_collect_s$seed
    # The surrogate collection ran the evaluator's cases without joint-speed noise; so does this one.
    # shellcheck disable=SC2046
    prep "$N" "${TRAIN[@]}" --velocity-noise 0.0 --inputs "$INPUTS" --updates "$COLLECT_UPDATES" --seed "$seed" \
      $(start_args "$STAGED") --collect-actor-inputs "${AXES4[@]}"
    launch "$N" 22000
    [[ $(status "$N") == completed ]] || die "$N did not complete"
    uv run --no-sync python "$HERE/native_inputs.py" "$PRED_DIR/s$seed" "$(run_dir "$N")" start_u1200 >> "$LOG" 2>&1 \
      || die "converting $N failed"
    PARTS+=("$PRED_DIR/s$seed")
  done
  uv run --no-sync python "$S/delay_predictor.py" merge "$PRED_DIR/merged" "${PARTS[@]}" >> "$LOG" 2>&1 \
    || die "merge failed"
  done_mark collect "$(sha "$PRED_DIR/merged/inputs.npz")"
else
  need_done collect
  STAGED=$STARTS/$(basename "$START")
fi
if reached predictor; then
  say "1. predictor: fitting ($EPOCHS epochs, $FOLDS folds) on Spark's CPU"
  nice -n 10 uv run --no-sync python "$S/delay_predictor.py" train "$PRED_DIR/merged" --epochs "$EPOCHS" \
    --folds "$FOLDS" > "$OUT/predictor_train.log" 2>&1 || die "predictor fit failed"
  done_mark predictor "$(sha "$PRED_DIR/merged/predictor.pt")"
else
  need_done predictor
fi
PRED=$PRED_DIR/merged/predictor.pt

# ---- 2. pfit1: PPO with predictor B in front, all five axes, in chunks that each fit one allocation
if reached pfit1; then
  FROM_CKPT=$STAGED; DONE_UPDATES=0; CHUNK=1
  while [[ $DONE_UPDATES -lt $PFIT_UPDATES ]]; do
    STEP=$(( PFIT_UPDATES - DONE_UPDATES < PFIT_CHUNK ? PFIT_UPDATES - DONE_UPDATES : PFIT_CHUNK ))
    IN=$R/${NAME}_pfit1_in$CHUNK; N=${NAME}_pfit1_c$CHUNK
    stage_in "$IN" "$FROM_CKPT" "$PRED"
    # A later chunk starts from the previous chunk's last checkpoint: the anchor holds that start.
    # shellcheck disable=SC2046
    prep "$N" "${TRAIN[@]}" --inputs "$INPUTS" --updates "$STEP" --seed 20261110 \
      $(start_args "$IN/$(basename "$FROM_CKPT")") --predictor "$IN/predictor.pt" \
      --predictor-sha "$(sha "$PRED")" --predict-controls 2 --anchor-weight 0.006 "${AXES5[@]}"
    launch "$N" 22000
    [[ $(status "$N") == completed ]] || die "$N did not complete"
    FROM_CKPT=$(run_dir "$N")/$(printf 'checkpoint_update%06d.pt' "$STEP")
    [[ -f $FROM_CKPT ]] || die "no $FROM_CKPT"
    DONE_UPDATES=$(( DONE_UPDATES + STEP )); CHUNK=$(( CHUNK + 1 ))
  done
  echo "$FROM_CKPT" > "$OUT/teacher.path"
  done_mark pfit1 "$(sha "$FROM_CKPT")"
else
  need_done pfit1
fi
TEACHER=$(cat "$OUT/teacher.path")

# ---- 3. bm0: distill teacher + predictor into one actor on the nylon + 0.75 kg body
BM0=${NAME}_bm0
if reached bm0; then
  IN=$R/${NAME}_bm0_in
  stage_in "$IN" "$TEACHER" "$PRED"
  # shellcheck disable=SC2046
  prep "$BM0" "${TRAIN[@]}" --inputs "$INPUTS" --updates "$BM0_UPDATES" --seed 20261110 \
    $(start_args "$IN/$(basename "$TEACHER")") --predictor "$IN/predictor.pt" --predictor-sha "$(sha "$PRED")" \
    --predict-controls 2 --distill --body nylon_0.75 "${AXES5[@]}"
  launch "$BM0" 22000
  [[ $(status "$BM0") == completed ]] || die "$BM0 did not complete"
  done_mark bm0 "$(sha "$(run_dir "$BM0")/$(printf 'checkpoint_update%06d.pt' "$BM0_UPDATES")")"
else
  need_done bm0
fi
STUDENT=$(run_dir "$BM0")/$(printf 'checkpoint_update%06d.pt' "$BM0_UPDATES")

# ---- 4. judge bm0 with main's walking-requirements judge, one replica per case
if reached judge; then
  for judge in "${JUDGES[@]}"; do
    IFS=_ read -r body axes seed <<< "$judge"
    N=${NAME}_judge_$judge
    EXTRA=()
    [[ $body == own ]] && EXTRA+=(--body nylon_0.75)
    [[ $axes == fitted ]] && EXTRA+=("${AXES5[@]}")
    prep "$N" --mode evaluate --num-envs 1 "${LEARNER[@]}" --inputs "$INPUTS" --seed "$seed" \
      --checkpoint "$STUDENT" --checkpoint-sha "$(sha "$STUDENT")" \
      --checkpoint-declaration-sha "$(sha "${STUDENT%.pt}.json")" \
      --allocation-profile flat_pilot_v1 --max-wall-seconds 21600 ${EXTRA[@]+"${EXTRA[@]}"}
    launch "$N" 22000
    [[ $(status "$N") == completed ]] || die "$N did not complete"
    # A run can complete with an evaluation that stopped early; every case must be judged.
    python3 - "$(run_dir "$N")" <<'COMPLETE' >> "$LOG" || die "$N judged an incomplete evaluation"
import json, sys
from pathlib import Path
ev = Path(sys.argv[1]) / "evaluation"
judgement = json.loads((ev / "judgement.json").read_text())
cases = json.loads((ev / "allocation.json").read_text())["cases"]
print(f"judged {judgement['judged_cases']} of {len(cases)}; failure {judgement.get('failure')}")
sys.exit(0 if judgement["judged_cases"] == len(cases) and not judgement.get("failure") else 1)
COMPLETE
  done
  done_mark judge "$(date '+%F %T')"
fi

# ---- 5. record
REC=$OUT/chain_record.txt
{
  echo "bm0 native chain record ($NAME)"
  echo "date: $(date '+%F %T %Z')"
  echo "repo commit: $COMMIT  smoke: $SMOKE  from: $FROM"
  echo "sha256:"
  echo "  start            $(sha "$START")  $START"
  echo "  admission inputs $(sha "$INPUTS")  $INPUTS"
  echo "  predictor        $(sha "$PRED")  $PRED"
  echo "  teacher (pfit1)  $(sha "$TEACHER")  $TEACHER"
  echo "  bm0              $(sha "$STUDENT")  $STUDENT"
  for f in "$0" "$HERE/native_inputs.py" "$S/delay_predictor.py"; do echo "  $(basename "$f")  $(sha "$f")"; done
  echo "judge (passes of the stage2_flat cases):"
  for judge in "${JUDGES[@]}"; do
    python3 - "$(run_dir "${NAME}_judge_$judge")" "$judge" <<'PASSES'
import json, sys
from pathlib import Path
path = Path(sys.argv[1]) / "evaluation/judgement.json"
if not path.is_file():
    print(f"  {sys.argv[2]}: no judgement.json")
else:
    judgement = json.loads(path.read_text())
    cases = judgement["cases"]
    planned = len(json.loads((path.parent / "allocation.json").read_text())["cases"])
    print(
        f"  {sys.argv[2]}: {sum(bool(c['pass']) for c in cases)} passed of {planned} "
        f"(judged {judgement['judged_cases']}, failure {judgement.get('failure')})"
    )
PASSES
  done
} > "$REC"
cat "$REC" >> "$LOG"
say "NATIVE CHAIN DONE. Record: $REC"
