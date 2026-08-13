#!/bin/bash
# C4b: mini-fleet, ONE complete rl1 iteration end to end.
#
#   bash launch_c4b.sh
#   GAMES=2000 N_BOXES=4 bash launch_c4b.sh
#   SKIP_PACK=1 bash launch_c4b.sh
#
# 4 gen boxes (SPOT, 4 lanes/vCPU) + 1 trainer (ON-DEMAND r7a.8xlarge, Sally's
# decision: it is the single worst reclaim exposure and ~$6 for the whole run).
# Flow: GO.json -> gen (fresh PS servers per batch) -> on-box harvest
# --only-ckpt -> jsonl shards + ONE games tar per box -> trainer pulls,
# tensorizes in parallel, train --rl --resume -> ckpt + metrics.json (entropy
# vs the 0.55 floor) -> 100-game anchor duel -> TRAIN_DONE -> all self-terminate.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_CODE="${S3_CODE:-truestate/rl1}"
S3_RUN="${S3_RUN:-truestate/rl1/c4b}"
GAMES="${GAMES:-2000}"
N_BOXES="${N_BOXES:-4}"
ITER="${ITER:-0}"
UD_MAX="${UD_MAX:-15360}"

REGIONS="${REGIONS:-us-east-2 us-east-1 us-west-2}"
GEN_TYPES="${GEN_TYPES:-m7a.4xlarge m6a.4xlarge r7a.4xlarge c7a.4xlarge}"
TRAINER_TYPE="${TRAINER_TYPE:-r7a.8xlarge}"
region_sg() { case "$1" in
  us-east-1) echo sg-095f0d0b0b2e3bf03 ;;
  us-east-2) echo sg-024075dbfb3236454 ;;
  us-west-2) echo sg-06f5f185337f11a7f ;;
esac; }
region_ami() { case "$1" in
  us-east-1) echo ami-09e41b4da286f446c ;;
  us-east-2) echo "${BAKED_AMI_USE2:-ami-0a31e8ebaa0595a73}" ;;
  us-west-2) echo ami-090bdb6d8c1222525 ;;
esac; }

TS="$(date -u +%Y%m%dT%H%M%SZ)"
ITER_PREFIX="$S3_RUN/iter$(printf '%04d' "$ITER")"
SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

if [ "${SKIP_PACK:-0}" != "1" ]; then
  S3_BUCKET="$BUCKET" S3_CODE="$S3_CODE" bash "$HERE/pack_code_rl.sh"
fi
$AWS s3 cp "$HERE/bootstrap_rl.sh" "s3://$BUCKET/$S3_CODE/bootstrap_rl.sh"

# ---- checkpoints. The "current policy" is a RENAMED copy of the BC anchor, so
# iteration 0 has a distinct basename from the anchor opponent -- that is what
# makes harvest --only-ckpt observable (rows_discarded_offpolicy > 0). It is
# also exactly the real run's shape: iter0000/ckpt.pt IS ts_g500k.pt by content.
ANCHOR_KEY="$S3_RUN/anchor/ts_g500k.pt"
CUR_KEY="$ITER_PREFIX/rl_i0.pt"
PER_BOX=$(( (GAMES + N_BOXES - 1) / N_BOXES ))

# SKIP_GO=1 + NO_TRAINER=1 + BOX_OFFSET=n: replace wedged gen boxes mid-run
# without re-signalling GO, re-uploading checkpoints, or disturbing a trainer
# that is already counting GEN_DONE markers.
if [ "${SKIP_GO:-0}" != "1" ]; then
$AWS s3 cp /Users/sallyliu/pokemon-fast-bot/truestate/ts_g500k.pt "s3://$BUCKET/$ANCHOR_KEY"
$AWS s3 cp "s3://$BUCKET/$ANCHOR_KEY" "s3://$BUCKET/$CUR_KEY"

cat > "$SCRATCH/GO.json" <<GOEOF
{
  "iter": $ITER,
  "ckpt_key": "$CUR_KEY",
  "anchor_key": "$ANCHOR_KEY",
  "opponents": ["$ANCHOR_KEY"],
  "weights": [0.125],
  "self_frac": ${SELF_FRAC:-0.875},
  "rl_lr": ${RL_LR:-5e-5},
  "games_per_box": $PER_BOX,
  "n_boxes": $N_BOXES,
  "launched": "$TS"
}
GOEOF
$AWS s3 cp "$SCRATCH/GO.json" "s3://$BUCKET/$ITER_PREFIX/GO.json"
echo "GO: $GAMES games over $N_BOXES boxes = $PER_BOX/box"
else
echo "SKIP_GO: reusing existing GO.json / checkpoints"
fi

AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)
BUCKET_REGION=$($AWS s3api get-bucket-location --bucket "$BUCKET" \
  --query 'LocationConstraint' --output text 2>/dev/null || echo None)
[ "$BUCKET_REGION" = "None" ] && BUCKET_REGION=us-east-1

make_ud() {   # $1=mode $2=box_tag  -> path to a SMALL stub (16 KB EC2 limit)
  # separate lines: `local a=$1 b=...$a...` is not reliably sequential
  local mode="$1"
  local tag="$2"
  local f="$SCRATCH/ud-$tag.sh"
  cat > "$f" <<STUBEOF
#!/bin/bash
export AWS_ACCESS_KEY_ID=$AKID
export AWS_SECRET_ACCESS_KEY=$ASEC
export AWS_DEFAULT_REGION=$BUCKET_REGION
export S3_BUCKET=$BUCKET
export S3_CODE=$S3_CODE
export S3_PREFIX=$S3_RUN/boxes/$tag
export S3_RUN=$S3_RUN
export MODE=$mode
export ITER=$ITER
export N_BOXES=$N_BOXES
export BOX_TAG=$tag
export LANES_PER_VCPU=${LANES_PER_VCPU:-4}
export LANES_PER_SERVER=${LANES_PER_SERVER:-6}
export FARM_TS_TEMP=1.0
export ITER_START=${ITER_START:-0}
export ITER_END=${ITER_END:-0}
export RL_LR=${RL_LR:-}
export NEXT_N_BOXES=${NEXT_N_BOXES:-}
export TOTAL_GAMES=${TOTAL_GAMES:-}
export PAIR_GATE_BLOCKING=${PAIR_GATE_BLOCKING:-1}
export DUEL_PAIRS=${DUEL_PAIRS:-50}
export DUEL_LANES=${DUEL_LANES:-12}
exec > /root/stub.log 2>&1
set -x
for i in 1 2 3 4 5; do
  aws s3 cp "s3://\$S3_BUCKET/\$S3_CODE/bootstrap_rl.sh" /root/bootstrap_rl.sh && break
  sleep 10
done
if [ ! -s /root/bootstrap_rl.sh ]; then
  echo "STUB: could not fetch bootstrap_rl.sh" > /dev/console
  aws s3 cp /root/stub.log "s3://\$S3_BUCKET/\$S3_PREFIX/STUB_FAILED.log" || true
  shutdown -h now
fi
bash /root/bootstrap_rl.sh
STUBEOF
  local sz; sz=$(wc -c < "$f" | tr -d ' ')
  [ "$sz" -lt "$UD_MAX" ] || { echo "user-data $sz B >= $UD_MAX" >&2; exit 1; }
  echo "$f"
}

ERRF="$SCRATCH/err"; : > "$ERRF"
SPOT='--instance-market-options MarketType=spot,SpotOptions={SpotInstanceType=one-time}'

launch_one() {  # $1=tag $2=ud $3=types $4=market -> "id region type"
  local tag="$1" ud="$2" types="$3" market="$4" id rg sg ami t
  for rg in $REGIONS; do
    sg=$(region_sg "$rg"); ami=$(region_ami "$rg")
    for t in $types; do
      id=$($AWS ec2 run-instances --region "$rg" --image-id "$ami" \
        --instance-type "$t" --key-name pokebot --security-group-ids "$sg" \
        $market \
        --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=80,VolumeType=gp3}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$tag}]" \
        --user-data "file://$ud" \
        --query 'Instances[0].InstanceId' --output text 2>>"$ERRF")
      if [ -n "$id" ] && [ "$id" != "None" ]; then echo "$id $rg $t"; return 0; fi
      sleep 3
    done
  done
  return 1
}

: >> "$HERE/.c4b_instances"
if [ "${NO_TRAINER:-0}" != "1" ]; then
  # trainer FIRST: it has the longest wait budget and boots while gen runs
  TR_UD=$(make_ud trainer "c4b-trainer-$TS")
  TR=$(launch_one "c4b-trainer-$TS" "$TR_UD" "$TRAINER_TYPE" "") || {
    echo "FAILED to launch trainer:" >&2; tail -10 "$ERRF" >&2; exit 1; }
  echo "trainer   : $TR (ON-DEMAND)"
  echo "$TR" >> "$HERE/.c4b_instances"
fi

GEN_BOXES="${GEN_BOXES:-$N_BOXES}"
OFF="${BOX_OFFSET:-0}"
# explicit zero-guard: BSD `seq 1 0` counts DOWN and prints "1 0", so a
# trainer-only relaunch silently launched two extra gen boxes.
[ "$GEN_BOXES" -gt 0 ] || { echo "GEN_BOXES=0: trainer-only launch, no gen boxes"; GEN_BOXES=0; }
for n in $([ "$GEN_BOXES" -gt 0 ] && seq $((OFF + 1)) $((OFF + GEN_BOXES))); do
  TAG="c4b-box$n-$TS"
  UDF=$(make_ud gen "$TAG")
  R=$(launch_one "$TAG" "$UDF" "$GEN_TYPES" "$SPOT") || {
    echo "FAILED to launch gen box $n:" >&2; tail -10 "$ERRF" >&2
    echo "launched so far:"; cat "$HERE/.c4b_instances" >&2; exit 1; }
  echo "gen box $n: $R (spot)"
  echo "$R" >> "$HERE/.c4b_instances"
done

echo
echo "run prefix : s3://$BUCKET/$ITER_PREFIX/"
echo "markers    : GEN_DONE_<box> x$N_BOXES, then TRAIN_DONE"
echo "results    : ckpt.pt  metrics.json  eval/anchor.json  games/games-<box>.tar.gz"
