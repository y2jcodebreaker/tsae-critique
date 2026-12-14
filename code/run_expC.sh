#!/usr/bin/env bash
# Experiment C fan-out: 4 arms x 3 paired seeds = 12 runs of 40,000 steps.
#
#   confirmatory pass (Amendment 3):
#       ARMS="T M1" POD_ID=0 N_PODS=2 bash code/run_expC.sh
#       ARMS="T M1" POD_ID=1 N_PODS=2 bash code/run_expC.sh
#   stretch pass, only if budget and clock survive:
#       ARMS="Tp" bash code/run_expC.sh
#
# Loop order is seed-major, so each seed completes across all arms before the
# next begins. Stopping early therefore leaves whole paired seeds, not fragments.
#
# Resumable: a run whose ae.pt already exists is skipped, so re-running after a
# crash costs nothing. Run it under tmux -- it outlives an ssh drop.
set -uo pipefail

SRC="${SRC:-/workspace/temporal-saes}"
ENTRY="$SRC/dictionary_learning/dictionary_learning"
OUT="${OUT:-/workspace/ckpt}"
LOG="${LOG:-/workspace/expC-log.tsv}"
STEPS="${STEPS:-40000}"
SEEDS="${SEEDS:-0 1 2}"
ARMS="${ARMS:-T M2 Tp M1}"
POD_ID="${POD_ID:-0}"
N_PODS="${N_PODS:-1}"

# Arms. M1 uses the baseline entrypoint and must NOT receive --temporal/
# --contrastive/--temp_alpha: train_baseline.py accepts them but its trainer_cfg
# ignores them, so passing them would describe a run that did not happen.
# --lr is likewise never passed: it is dead in both entrypoints and the real
# learning rate is the hardcoded 3e-4 (gate G1c).
arm_cmd() {
  case "$1" in
    T)  echo "train_temporal.py --temporal r --contrastive --temp_alpha 0.1" ;;
    M2) echo "train_temporal.py --temporal r --temp_alpha 0.1" ;;
    Tp) echo "train_temporal.py --temporal p --contrastive --temp_alpha 0.1" ;;
    M1) echo "train_baseline.py" ;;
    *)  echo "UNKNOWN" ;;
  esac
}

COMMON="--model EleutherAI/pythia-160m --layer 8 --k 20 --expansion-factor 32 \
--batch-size 512 --max-steps $STEPS --validate-every-n-steps 1000000 --disable-wandb"

[ -f "$LOG" ] || printf 'run\tarm\tseed\tsteps\twall_s\tstatus\tfinished_at\n' > "$LOG"
mkdir -p "$OUT"
cd "$ENTRY" || { echo "no such dir: $ENTRY"; exit 1; }

idx=0; ran=0; skipped=0; failed=0
for seed in $SEEDS; do
  for arm in $ARMS; do
    if [ $(( idx % N_PODS )) -ne "$POD_ID" ]; then idx=$((idx+1)); continue; fi
    idx=$((idx+1))
    name="${arm}_seed${seed}"
    ckpt="$OUT/$name/trainer_0/ae.pt"
    if [ -f "$ckpt" ]; then
      echo "[skip] $name - ae.pt already present"
      skipped=$((skipped+1)); continue
    fi
    echo "[run ] $name   ($(date +%H:%M:%S))"
    START=$SECONDS
    # shellcheck disable=SC2086
    python $(arm_cmd "$arm") $COMMON --seed "$seed" \
        --save-path "$OUT" --run-name "$name" > "$OUT/${name}.out" 2>&1
    rc=$?
    WALL=$(( SECONDS - START ))
    if [ $rc -eq 0 ] && [ -f "$ckpt" ]; then
      st=ok; ran=$((ran+1))
    else
      st="FAIL(rc=$rc)"; failed=$((failed+1))
      echo "       ^ failed; last lines of $OUT/${name}.out:"
      tail -5 "$OUT/${name}.out" | sed 's/^/         /'
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$name" "$arm" "$seed" "$STEPS" "$WALL" "$st" "$(date -Iseconds)" >> "$LOG"
    echo "       $st  ${WALL}s"
  done
done

echo
echo "pod $POD_ID of $N_PODS, arms [$ARMS] seeds [$SEEDS]: $ran ran, $skipped skipped, $failed failed"
echo "log: $LOG"
[ "$failed" -eq 0 ] || exit 1
