#!/bin/bash
# Data-scaling ablation (Sally 2026-08-09): train the true-state net on nested
# 100k / 250k / 500k game pools against ONE fixed val pool, all on EC2 spot
# (the Mac's 8 cores would take ~a week for the trio; spec puts the 500k run
# alone at ~33 h on 64 vCPU).
#
# Runs on the Mac in the background:
#   1. wait for the farm fleet to finish (quota is fully consumed until then)
#   2. launch ONE harvest box: sync raw rows for pool+val boxes, harvest.py
#      per box -> shards -> s3://.../ablation1/shards/box-N/, then a 300-step
#      train canary (fail loud) -> ABLATION_HARVEST_DONE
#   3. launch THREE train boxes (100k/250k/500k), each: download its pool's
#      shards + the val shards, train.py --val-dir, upload runs/ after every
#      epoch -> TRAIN_DONE_<name>
#
# Pools (nested, by whole box; ~20.8k games/box):
#   100k = boxes 1-5     250k = boxes 1-12     500k = boxes 1-24
#   VAL  = boxes 64-65 (disjoint from every pool)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="/Users/sallyliu/pokemon-fast-bot"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="pokebot-valuenet-389825051723"
REGION=us-east-2
SG=sg-024075dbfb3236454
AMI=ami-0287b59d88f3fe375
S3AB="truestate/ablation1"
AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)

# Sally 2026-08-09: stop the farm at 500k, train from that. So 500k is now the
# WHOLE corpus, not a slice of 1M -- pools are re-cut over the 65 boxes that
# actually ran (~7.7k games each at drain) and the val pool comes off the top.
# 100k ~ boxes 1-13, 250k ~ boxes 1-33, 500k = every non-val box.
# AS ACTUALLY RUN 2026-08-09 (the live process read these values before the
# corpus was final, so the run's real ladder is 127k / 309k / 438k, not the
# round numbers in the box names -- a valid nested ladder either way):
#   g100k = boxes 1-13  = 126,788 games
#   g250k = boxes 1-33  = 309,455 games
#   g500k = boxes 1-61  = 438,382 games
#   VAL   = boxes 62-65 =  11,517 games (disjoint from every pool)
# Final corpus 449,899 games. Per-box counts are uneven (2,443-11,152) because
# boxes were relaunched at different times -- cut pools by CUMULATIVE count,
# not by box index, if you re-run this.
POOL_100="$(seq 1 13 | tr '\n' ' ')"
POOL_250="$(seq 1 33 | tr '\n' ' ')"
POOL_500="$(seq 1 61 | tr '\n' ' ')"
VAL_BOXES="62 63 64 65"

log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }

# ---- 0. pack + upload the trainer code (small: truestate/*.py + vocab) -----
TAR=$(mktemp -d)/trainer.tar.gz
COPYFILE_DISABLE=1 tar czf "$TAR" --no-mac-metadata --exclude='._*' \
  -C "$ROOT" truestate/harvest.py truestate/tensorize.py truestate/model.py \
  truestate/train.py truestate/eval_policy.py truestate/vocab.json
$AWS s3 cp "$TAR" "s3://$BUCKET/$S3AB/trainer.tar.gz" --quiet
log "trainer code uploaded"

# ---- 1. wait for the farm to release quota ---------------------------------
log "waiting for farm fleet to finish (checks every 2 min)..."
while true; do
  n=0
  for r in us-east-2 us-east-1 us-west-2; do
    c=$($AWS ec2 describe-instances --region $r \
      --filters "Name=tag:Name,Values=tsfarm-*" "Name=instance-state-name,Values=running,pending" \
      --query 'length(Reservations[].Instances[])' --output text 2>/dev/null)
    n=$((n + ${c:-0}))
  done
  [ "$n" -eq 0 ] && break
  sleep 120
done
log "fleet done — quota free"

# Track 1 rides the same trigger: round-6 conformance sweep (fresh 100k) starts
# the moment quota frees, alongside the ablation (64 vCPU each; both fit).
FIRST=117 COUNT=10 nohup bash "$ROOT/foul-play/tools/conformance/gate5_chain.sh" \
  > "$ROOT/foul-play/tools/conformance/round6.log" 2>&1 &
log "round-6 sweep chain launched (FIRST=117), log: foul-play/tools/conformance/round6.log"

launch() {  # $1 tag, $2 type, $3 user-data file
  local id="" t
  for t in $2; do
    for a in 1 2 3; do
      id=$($AWS ec2 run-instances --region $REGION --image-id $AMI \
        --instance-type "$t" --key-name pokebot --security-group-ids $SG \
        --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time}' \
        --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=300,VolumeType=gp3}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$1}]" \
        --user-data "file://$3" --query 'Instances[0].InstanceId' --output text 2>/dev/null)
      [ -n "$id" ] && [ "$id" != "None" ] && { echo "$id"; return 0; }
      sleep 20
    done
  done
  return 1
}

ud_header() {  # common user-data prelude
  cat <<EOF
#!/bin/bash
set -x
export AWS_ACCESS_KEY_ID=$AKID AWS_SECRET_ACCESS_KEY=$ASEC AWS_DEFAULT_REGION=$REGION
cd /opt
aws s3 cp s3://$BUCKET/$S3AB/trainer.tar.gz - | tar xz
/opt/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
EOF
}

# ---- 2. harvest box --------------------------------------------------------
UD=$(mktemp -d)/ud-harvest.sh
{
  ud_header
  cat <<EOF
for n in $POOL_500 $VAL_BOXES; do
  mkdir -p /opt/raw/box-\$n
  aws s3 sync s3://$BUCKET/truestate/farm1/box-\$n/farm/ /opt/raw/box-\$n/ --quiet
  /opt/venv/bin/python /opt/truestate/harvest.py /opt/raw/box-\$n /opt/shards/box-\$n \
    > /opt/harvest-\$n.json 2>/opt/harvest-\$n.err
  aws s3 sync /opt/shards/box-\$n s3://$BUCKET/$S3AB/shards/box-\$n/ --quiet
  aws s3 cp /opt/harvest-\$n.json s3://$BUCKET/$S3AB/stats/box-\$n.json
  rm -rf /opt/raw/box-\$n
done
# canary: 300 steps on one box's shards; abort the whole ablation loudly if it dies
timeout 1800 /opt/venv/bin/python /opt/truestate/train.py \
  --shards /opt/shards/box-64 --epochs 1 --batch-size 512 --threads 60 \
  --out /opt/canary > /opt/canary.log 2>&1 &
CPID=\$!; sleep 900; kill \$CPID 2>/dev/null
grep -q "params=" /opt/canary.log \
  && aws s3 cp /opt/canary.log s3://$BUCKET/$S3AB/ABLATION_HARVEST_DONE \
  || aws s3 cp /opt/canary.log s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED
shutdown -h now
EOF
} > "$UD"
HID=$(launch "ts-ablation-harvest" "r7a.16xlarge r6a.16xlarge r5.16xlarge" "$UD") \
  || { log "FATAL: harvest box launch failed"; exit 1; }
log "harvest box: $HID"

log "waiting for harvest + canary..."
while true; do
  $AWS s3 ls "s3://$BUCKET/$S3AB/ABLATION_HARVEST_DONE" >/dev/null 2>&1 && break
  $AWS s3 ls "s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED" >/dev/null 2>&1 \
    && { log "FATAL: train canary failed — see s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED"; exit 1; }
  sleep 180
done
log "harvest + canary OK"

# ---- 3. three train boxes --------------------------------------------------
train_box() {  # $1 name, $2 pool-boxes, $3 instance-types, $4 threads
  local UD=$(mktemp -d)/ud-train-$1.sh
  {
    ud_header
    cat <<EOF
# per-box shard files share names (shard-0000...), so each box gets its own
# subdir and train.py receives a glob (read_shards accepts dir OR glob)
for n in $2; do aws s3 sync s3://$BUCKET/$S3AB/shards/box-\$n/ /opt/pool/box-\$n/ --quiet; done
for n in $VAL_BOXES; do aws s3 sync s3://$BUCKET/$S3AB/shards/box-\$n/ /opt/val/box-\$n/ --quiet; done
( while true; do sleep 600; aws s3 sync /opt/runs s3://$BUCKET/$S3AB/runs/$1/ --quiet; done ) &
/opt/venv/bin/python /opt/truestate/train.py \
  --shards '/opt/pool/*/*.jsonl.gz' --val-dir '/opt/val/*/*.jsonl.gz' \
  --epochs 6 --batch-size 512 --threads $4 --out /opt/runs \
  > /opt/train.log 2>&1
aws s3 sync /opt/runs s3://$BUCKET/$S3AB/runs/$1/ --quiet
aws s3 cp /opt/train.log s3://$BUCKET/$S3AB/runs/$1/train.log
aws s3 cp /opt/train.log s3://$BUCKET/$S3AB/TRAIN_DONE_$1
shutdown -h now
EOF
  } > "$UD"
  local id=$(launch "ts-ablation-$1" "$3" "$UD") || { log "FATAL: $1 launch failed"; return 1; }
  log "train box $1: $id"
}

# per-box shard files are named shard-0000... within each box dir; the sync
# into one flat /opt/pool would collide. Download per box dir instead.
train_box g100k "$POOL_100" "c7a.8xlarge m7a.8xlarge c6a.8xlarge" 30
train_box g250k "$POOL_250" "c7a.16xlarge m7a.16xlarge c6a.16xlarge" 60
train_box g500k "$POOL_500" "r7a.16xlarge r6a.16xlarge r5.16xlarge" 60
log "all three train boxes launched; results land in s3://$BUCKET/$S3AB/runs/"
