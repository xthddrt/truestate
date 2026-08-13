#!/bin/bash
# BC ATTRIBUTION CONTROL -- runs on the Vast 4090 box.
#
#   AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... bash bc_control_job.sh
#
# Question: does the true-state net have headroom left under PLAIN supervised
# learning? ts_g500k is epoch=1. If 5 epochs of the SAME recipe move val
# policy-top1 / value-AUC and beat the anchor in a duel, then RL's ~0 Elo is an
# RL-objective problem. If 5 epochs also flatline, the ceiling is the
# architecture or the data, and no amount of RL tuning was ever going to pay.
#
# CONTROL DISCIPLINE: batch 512, lr 3e-4, wd 0.01 -- ts_g500k's ORIGINAL
# hyperparameters. Only --epochs changes. bs 8192 would be ~4x faster on the
# GPU and would also make the comparison meaningless, so it is NOT used.
set -euo pipefail
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
SRC="${SRC_PREFIX:-truestate/ablation1/shards}"
DST="${DST_PREFIX:-truestate/bc_control}"
WORK="${WORK:-/workspace/bc}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
RUN="$DST/$TS"
EPOCHS="${EPOCHS:-5}"
JOBS="${JOBS:-24}"
TRAIN_BOXES="${TRAIN_BOXES:-$(seq 1 61)}"
VAL_BOXES="${VAL_BOXES:-62 63 64 65}"
PY="${PY:-python}"
TS_DIR="${TS_DIR:-/workspace/truestate}"

mkdir -p "$WORK/train" "$WORK/val" "$WORK/out"
exec > >(tee -a "$WORK/bc_control.log") 2>&1
echo "=== BC control $TS  epochs=$EPOCHS  run=$RUN"

fail() { echo "BC_CONTROL_FAILED: $*"; aws s3 cp "$WORK/bc_control.log" \
  "s3://$BUCKET/$RUN/FAILED.log" || true; exit 1; }

# ---------------------------------------------------------------- fetch
# One `aws s3 cp --recursive` per box, backgrounded: the pool is ~60 prefixes
# and a single recursive walk of the parent is the slow path farm1 hit.
fetch() {  # $1=dest  $2...=box numbers
  local dest="$1"; shift
  local b pids=()
  for b in "$@"; do
    ( aws s3 cp "s3://$BUCKET/$SRC/box-$b/" "$dest/box-$b/" \
        --recursive --exclude "*" --include "*.jsonl.gz" --quiet 2>/dev/null || true ) &
    pids+=($!)
    while [ "$(jobs -rp | wc -l)" -ge 16 ]; do sleep 0.5; done
  done
  # bare `wait` also waits on the log tee (an immortal child) = deadlock;
  # wait only on the fetch pids
  wait "${pids[@]}"
}
echo "--- fetching train shards"; fetch "$WORK/train" $TRAIN_BOXES
echo "--- fetching val shards";   fetch "$WORK/val"   $VAL_BOXES
# flatten: box prefixes all name their shards shard-0000.jsonl.gz
flatten() {
  local src="$1" dst="$2" i=0 f
  mkdir -p "$dst"
  for f in "$src"/*/*.jsonl.gz; do
    [ -f "$f" ] || continue
    ln -f "$f" "$(printf '%s/shard-%05d.jsonl.gz' "$dst" "$i")"; i=$((i + 1))
  done
  echo "$i"
}
NTR=$(flatten "$WORK/train" "$WORK/train_flat")
NVA=$(flatten "$WORK/val" "$WORK/val_flat")
echo "train shards=$NTR  val shards=$NVA"
[ "$NTR" -gt 0 ] && [ "$NVA" -gt 0 ] || fail "no shards fetched"

# ---------------------------------------------------------------- RAM gate
# Encoded rows are ~5 KB each and train.py holds the whole pool as tensors. A
# 33M-row pool is ~165 GB; discovering that by OOM at hour one is the failure
# mode this check exists to prevent. Fail LOUD with the number instead.
ROWS=$($PY - "$WORK/train_flat" <<'PYEOF'
import glob, gzip, os, sys
# count rows in a 3-shard sample and scale by total bytes -- counting 33M lines
# would itself take minutes
paths = sorted(glob.glob(os.path.join(sys.argv[1], "*.jsonl.gz")))
samp = paths[:3]
n = sum(sum(1 for _ in gzip.open(p, "rb")) for p in samp)
sb = sum(os.path.getsize(p) for p in samp) or 1
tb = sum(os.path.getsize(p) for p in paths)
print(int(n * tb / sb))
PYEOF
)
MEM_KB=$(awk '/MemTotal/{print $2}' /proc/meminfo)
NEED_GB=$(( ROWS * 5 / 1000000 ))
HAVE_GB=$(( MEM_KB / 1024 / 1024 ))
echo "rows~$ROWS  tensors~${NEED_GB}GB  RAM=${HAVE_GB}GB"
if [ "$NEED_GB" -gt $(( HAVE_GB * 8 / 10 )) ]; then
  fail "pool needs ~${NEED_GB}GB of tensors but box has ${HAVE_GB}GB RAM. \
Re-run with MAX_ROWS set (subsample), or use a bigger-RAM host. Refusing to OOM \
three hours in."
fi

# ---------------------------------------------------------------- train
# background uploader: every epoch's artifacts reach S3 as they appear, so a
# host that dies at epoch 4 still leaves 3 real points behind
( while true; do
    aws s3 cp "$WORK/out" "s3://$BUCKET/$RUN/" --recursive \
      --exclude "*" --include "ckpt_ep*.pt" --include "val_ep*.json" --quiet || true
    aws s3 cp "$WORK/bc_control.log" "s3://$BUCKET/$RUN/bc_control.log" --quiet || true
    sleep 60
  done ) &
SYNC=$!
trap 'kill $SYNC 2>/dev/null || true' EXIT

# Pre-tensorize with the spawn-safe standalone (proven on a Vast GPU box) so
# train.py's own jsonl encoder pool NEVER runs here: that pool forks after
# CUDA is initialized, and forked children of a CUDA process die abruptly
# (both BrokenProcessPool failures, runs 211954Z and 212334Z).
echo "--- pre-tensorizing (spawn-safe)"
$PY "$TS_DIR/tensorize_shards.py" "$WORK/train_flat" "$WORK/train_pt" --jobs "$JOBS" \
  || fail "tensorize train_flat failed"
$PY "$TS_DIR/tensorize_shards.py" "$WORK/val_flat" "$WORK/val_pt" --jobs "$JOBS" \
  || fail "tensorize val_flat failed"

$PY "$TS_DIR/train.py" \
  --shards "$WORK/train_pt" --val-dir "$WORK/val_pt" \
  --out "$WORK/out" --epochs "$EPOCHS" \
  --batch-size 512 --lr 3e-4 --wd 0.01 \
  --device cuda --bf16 --num-workers "$JOBS" --threads "$JOBS" \
  --save-per-epoch || fail "train.py exited nonzero"

# ---------------------------------------------------------------- publish
aws s3 cp "$WORK/out" "s3://$BUCKET/$RUN/" --recursive \
  --exclude "*" --include "ckpt_ep*.pt" --include "val_ep*.json" --include "ckpt.pt"
$PY - "$WORK/out" "$EPOCHS" <<'PYEOF' > "$WORK/out/summary.json"
import json, os, sys
out, eps = sys.argv[1], int(sys.argv[2])
rows = []
for e in range(1, eps + 1):
    p = os.path.join(out, f"val_ep{e}.json")
    if os.path.exists(p):
        rows.append(json.load(open(p)))
print(json.dumps({"epochs": rows}, indent=1))
PYEOF
aws s3 cp "$WORK/out/summary.json" "s3://$BUCKET/$RUN/summary.json"
echo "{\"t\":\"$(date -u +%FT%TZ)\",\"run\":\"$RUN\"}" > "$WORK/DONE"
aws s3 cp "$WORK/DONE" "s3://$BUCKET/$RUN/BC_CONTROL_DONE"
echo "BC CONTROL DONE -> s3://$BUCKET/$RUN/"
