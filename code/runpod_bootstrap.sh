#!/usr/bin/env bash
# Experiment C on RunPod: environment, seed patch, gate G2, gate G3 timing.
#
#   bash code/runpod_bootstrap.sh
#
# Assumes a RunPod PyTorch image (torch + CUDA already present) and network access.
# Leaves a working tree at $WORK and prints the G3 projection at the end.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # absolute: survives the cd below
WORK="${WORK:-/workspace}"
SRC="$WORK/temporal-saes"
ENTRY="$SRC/dictionary_learning/dictionary_learning"

echo "=============== 0. environment ==============="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"

echo "=============== 1. clone ==============="
mkdir -p "$WORK"
[ -d "$SRC/.git" ] || git clone https://github.com/AI4LIFE-GROUP/temporal-saes.git "$SRC"
git -C "$SRC" log -1 --format='clone at %h %ad %s' --date=short

echo "=============== 2. deps ==============="
pip install -q "nnsight>=0.3.0,<0.4.0" "datasets<4.0.0" "transformers>=4.57" einops tqdm numpy scikit-learn
pip install -q -e "$SRC/dictionary_learning" 2>/dev/null || echo "  (editable install skipped; using sys.path)"

echo "=============== 3. seed patch ==============="
python - "$ENTRY" <<'PYEOF'
import io, sys
entry = sys.argv[1]
for fname, anchor in (
    ("train_temporal.py", '        "contrastive": args.contrastive,\n'),
    ("train_baseline.py", '        "group_weights": [0.2, 0.8],\n'),
):
    path = f"{entry}/{fname}"
    s = io.open(path, encoding="utf-8").read()
    if '"seed": args.seed' in s:
        print(f"  {fname}: already patched")
        continue
    assert s.count(anchor) == 1, f"anchor not unique in {fname}"
    io.open(path, "w", encoding="utf-8").write(s.replace(anchor, anchor + '        "seed": args.seed,\n'))
    print(f"  {fname}: patched")
PYEOF

echo "=============== 4. gate G2 (pairing) ==============="
python -I "$HERE/gate_g2_pairing.py" "$SRC" || { echo "G2 FAILED - stop, do not spend the seed budget"; exit 1; }

if [ -n "${SKIP_G3:-}" ]; then
  echo "=============== 5. gate G3 SKIPPED (SKIP_G3 set) ==============="
  echo "  environment is ready; launch run_expC.sh directly."
  exit 0
fi

echo "=============== 5. gate G3 (timing) ==============="
# Two short runs at different step counts. The SLOPE is the true per-step cost;
# the intercept is fixed startup (model load, buffer fill). A single run would
# conflate the two and over-project the 40k-step cost.
cd "$ENTRY"
# warmup_steps is hardcoded to 1000 in both trainer_cfg dicts and the LR
# schedule asserts warmup < steps, so any timing run must exceed 1000 steps.
declare -A WALL
for N in 1100 1500; do
  echo "  --- timing run, $N steps"
  START=$SECONDS
  python train_temporal.py \
      --model EleutherAI/pythia-160m --layer 8 \
      --temporal r --contrastive --temp_alpha 0.1 \
      --k 20 --expansion-factor 32 --batch-size 512 \
      --max-steps "$N" --validate-every-n-steps 1000000 \
      --seed 0 --disable-wandb \
      --save-path "$WORK/ckpt" --run-name "g3_timing_$N" \
      2>&1 | tail -3
  WALL[$N]=$(( SECONDS - START ))
  echo "  STEPS=$N WALL=${WALL[$N]}s"
done

echo
echo "=============== 6. projection ==============="
python -I "$HERE/g3_project.py" "${WALL[1100]}" "${WALL[1500]}" "${PRICE:-2.09}" "${PODS:-2}"
