#!/bin/bash
# Launch the true-state teacher farm fleet: N spot boxes, each running
# LANES_PER_BOX lanes split across ceil(LANES_PER_BOX / LANES_PER_SERVER) local
# PS servers, syncing rows/manifest/teams to
#   s3://<bucket>/truestate/farm1/box-<n>/
# every 60 s and self-terminating on GAMES_PER_BOX or /opt/DRAIN.
#
#   BOXES=8 LANES_PER_BOX=24 GAMES_PER_BOX=62500 bash launch_fleet.sh
#
# Env: BOXES, LANES_PER_BOX, LANES_PER_SERVER (6), GAMES_PER_BOX (0 = until
#      DRAIN), TYPES (fallback list), AMI, S3_CODE, S3_FLEET, SKIP_PACK.
#
# Sizing: pick LANES_PER_BOX from the canary's best rung, then
#   BOXES = ceil(TOTAL_GAMES / (games_per_hour_box * HOURS))
# Drain the whole fleet early with:
#   for i in $(aws ec2 describe-instances --filters Name=tag:Name,Values=tsfarm-* ...)
#   ssh ec2-user@<ip> sudo touch /opt/DRAIN
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_CODE="${S3_CODE:-truestate/farm1}"
S3_FLEET="${S3_FLEET:-truestate/farm1}"
# quota is per-region (~500 spot vCPU each); the 1M fleet spans all three.
# Non-default regions need the AMI copied + SG/key created there first.
REGION="${REGION:-us-east-2}"
case "$REGION" in
  us-east-2) SG="${SG:-sg-024075dbfb3236454}"; AMI="${AMI:-ami-0287b59d88f3fe375}" ;;
  us-east-1) SG="${SG:-sg-095f0d0b0b2e3bf03}"; AMI="${AMI:-ami-09e41b4da286f446c}" ;;
  us-west-2) SG="${SG:-sg-06f5f185337f11a7f}"; AMI="${AMI:-ami-090bdb6d8c1222525}" ;;
  *) SG="${SG:?set SG for $REGION}"; AMI="${AMI:?set AMI for $REGION}" ;;
esac
BOXES="${BOXES:?set BOXES}"
LANES_PER_BOX="${LANES_PER_BOX:?set LANES_PER_BOX (from the canary)}"
LANES_PER_SERVER="${LANES_PER_SERVER:-6}"
GAMES_PER_BOX="${GAMES_PER_BOX:-0}"
TYPES="${TYPES:-c7a.4xlarge m7a.4xlarge c7i.4xlarge c6a.4xlarge m6a.4xlarge}"

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

if [ "${SKIP_PACK:-0}" != "1" ]; then
  S3_BUCKET="$BUCKET" S3_CODE="$S3_CODE" bash "$HERE/pack_code.sh"
fi

AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)

# cheapest-AZ pin: 5-15% under an unpinned launch. Caveat, same as the ladder
# fleet: one AZ correlates spot reclaims -- acceptable, boxes are independent and
# a relaunch costs ~5 min.
BASE_TYPE="${TYPES%% *}"
CHEAP_AZ=$($AWS ec2 describe-spot-price-history --region "$REGION" \
  --instance-types "$BASE_TYPE" --product-descriptions "Linux/UNIX" \
  --start-time "$(date -u +%Y-%m-%dT%H:%M:%S)" \
  --query 'SpotPriceHistory[*].[AvailabilityZone,SpotPrice]' --output text \
  | sort -k2 -n | head -1 | cut -f1)
SUBNET=$($AWS ec2 describe-subnets --region "$REGION" \
  --filters "Name=availability-zone,Values=$CHEAP_AZ" "Name=default-for-az,Values=true" \
  --query 'Subnets[0].SubnetId' --output text)
if [ "${ANY_AZ:-0}" = "1" ]; then SUBNET=""; echo "AZ: any (spot spread)" >&2
else echo "cheapest AZ: $CHEAP_AZ ($SUBNET)" >&2; fi

launch() {  # $1=name tag  $2=user-data file -> instance id
  local tag="$1" ud="$2" id="" attempt t
  for attempt in 1 2 3 4 5; do
    for t in $TYPES; do
      id=$($AWS ec2 run-instances --region "$REGION" --image-id "$AMI" \
        --instance-type "$t" ${SUBNET:+--subnet-id "$SUBNET"} \
        --key-name pokebot --security-group-ids "$SG" \
        --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time}' \
        --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=100,VolumeType=gp3}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$tag}]" \
        --user-data "file://$ud" \
        --query 'Instances[0].InstanceId' --output text 2>/dev/null)
      if [ -n "$id" ] && [ "$id" != "None" ]; then echo "$id"; return 0; fi
      sleep 5   # back-to-back calls draw RequestLimitExceeded, which looks
                # exactly like a capacity miss and demotes the type for no reason
    done
    sleep 45
  done
  return 1
}

# BOXES_ONLY="3 7": relaunch just those box numbers (supervisor's reclaim path);
# otherwise launch 1..BOXES.
BOX_LIST="${BOXES_ONLY:-$(seq 1 "$BOXES")}"
for n in $BOX_LIST; do
  {
    echo '#!/bin/bash'
    echo "export AWS_ACCESS_KEY_ID=$AKID"
    echo "export AWS_SECRET_ACCESS_KEY=$ASEC"
    echo "export AWS_DEFAULT_REGION=$REGION"
    echo "export S3_BUCKET=$BUCKET"
    echo "export S3_CODE=$S3_CODE"
    echo "export S3_PREFIX=$S3_FLEET/box-$n"
    echo "export MODE=farm"
    echo "export LANES=$LANES_PER_BOX"
    echo "export LANES_PER_SERVER=$LANES_PER_SERVER"
    echo "export GAMES_TARGET=$GAMES_PER_BOX"
    cat "$HERE/bootstrap.sh"
  } > "$SCRATCH/ud-box-$n.sh"
  ID=$(launch "tsfarm-box-$n" "$SCRATCH/ud-box-$n.sh") \
    || { echo "FAILED to launch box $n on any of: $TYPES" >&2; exit 1; }
  echo "box-$n $ID"
done
