#!/bin/bash
# ONE spot box that ramps the teacher farm through a list of lane counts and
# writes games/hour at each rung to S3, then self-terminates.
#
#   bash launch_canary.sh                    # 8 16 24 32 lanes, 15 min each
#   RUNGS="8 16 24 32 48" RUNG_SECONDS=600 bash launch_canary.sh
#   SKIP_PACK=1 bash launch_canary.sh        # reuse the uploaded code.tar.gz
#
# Result: s3://<bucket>/truestate/farm1/canary/canary_result.json
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="/Users/sallyliu/pokemon-fast-bot"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_CODE="${S3_CODE:-truestate/farm1}"
S3_PREFIX="${S3_PREFIX:-truestate/farm1/canary}"
REGION=us-east-2
SG=sg-024075dbfb3236454
# Explicit AMI: this IAM user lacks ssm:GetParameters, so resolve:ssm:... fails.
# Default is the BAKED ladder image -- /opt/venv already carries foul-play's deps
# and the poke-engine wheel; only node is missing and bootstrap.sh installs it.
AMI="${AMI:-ami-0287b59d88f3fe375}"
RUNGS="${RUNGS:-8 16 24 32}"
RUNG_SECONDS="${RUNG_SECONDS:-900}"
WARM_SECONDS="${WARM_SECONDS:-300}"
LANES_PER_SERVER="${LANES_PER_SERVER:-6}"
# 16 vCPU box. Fallbacks are all 16 vCPU too, so a capacity miss does not
# silently change what the saturation numbers mean.
TYPES="${TYPES:-c7a.4xlarge m7a.4xlarge c7i.4xlarge c6a.4xlarge m6a.4xlarge}"

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

if [ "${SKIP_PACK:-0}" != "1" ]; then
  S3_BUCKET="$BUCKET" S3_CODE="$S3_CODE" bash "$HERE/pack_code.sh"
fi

$AWS s3 rm "s3://$BUCKET/$S3_PREFIX/canary_result.json" >/dev/null 2>&1 || true
$AWS s3 rm "s3://$BUCKET/$S3_PREFIX/CANARY_DONE" >/dev/null 2>&1 || true
$AWS s3 rm "s3://$BUCKET/$S3_PREFIX/FAILED.log" >/dev/null 2>&1 || true

AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)
{
  echo '#!/bin/bash'
  echo "export AWS_ACCESS_KEY_ID=$AKID"
  echo "export AWS_SECRET_ACCESS_KEY=$ASEC"
  echo "export AWS_DEFAULT_REGION=$REGION"
  echo "export S3_BUCKET=$BUCKET"
  echo "export S3_CODE=$S3_CODE"
  echo "export S3_PREFIX=$S3_PREFIX"
  echo "export MODE=canary"
  echo "export RUNGS='$RUNGS'"
  echo "export RUNG_SECONDS=$RUNG_SECONDS"
  echo "export WARM_SECONDS=$WARM_SECONDS"
  echo "export LANES_PER_SERVER=$LANES_PER_SERVER"
  cat "$HERE/bootstrap.sh"
} > "$SCRATCH/ud-canary.sh"

# Retry across instance types, then across time: spot capacity churns.
# The 5 s gap matters -- back-to-back run-instances calls draw RequestLimitExceeded,
# which is indistinguishable from a capacity miss here and silently demotes the
# launch to a slower fallback type (observed 2026-08-09: c7a/m7a/c7i/c6a all
# "failed", then c7a succeeded on its own a minute later).
launch() {
  local tag="$1" ud="$2" id="" attempt t
  # ONDEMAND=1: a one-shot measurement box must not vanish mid-ramp. The first
  # canary was spot-reclaimed at rung 1 (8 lanes) and measured nothing; a ~2h
  # on-demand 4xlarge is a few dollars and guarantees the full ramp completes.
  local market='--instance-market-options MarketType=spot,SpotOptions={SpotInstanceType=one-time}'
  [ "${ONDEMAND:-0}" = "1" ] && market=""
  for attempt in 1 2 3 4 5; do
    for t in $TYPES; do
      id=$($AWS ec2 run-instances --region "$REGION" --image-id "$AMI" \
        --instance-type "$t" --key-name pokebot --security-group-ids "$SG" \
        $market \
        --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=40,VolumeType=gp3}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$tag}]" \
        --user-data "file://$ud" \
        --query 'Instances[0].InstanceId' --output text 2>/dev/null)
      if [ -n "$id" ] && [ "$id" != "None" ]; then echo "$id"; return 0; fi
      sleep 5
    done
    sleep 45
  done
  return 1
}

ID=$(launch "truestate-farm-canary" "$SCRATCH/ud-canary.sh") \
  || { echo "FAILED to launch canary on any of: $TYPES" >&2; exit 1; }
echo "canary $ID"
echo "result: s3://$BUCKET/$S3_PREFIX/canary_result.json"
