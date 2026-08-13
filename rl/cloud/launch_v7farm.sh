#!/bin/bash
# v7 teacher-data campaign launcher (gen9randombattle, v6 champion @ 100ms/1 world).
#
#   # C1 density canary: one box, rungs at the REAL config
#   MODE=c4a BOXES_USE2=1 RUNGS="64 96 128" RUNG_SECONDS=1500 WARM_SECONDS=300 \
#     bash launch_v7farm.sh
#
#   # C2 mini-fleet across two regions
#   MODE=v7farm BOXES_USE2=4 BOXES_USE1=4 GAMES_PER_BOX=100000 SKIP_PACK=1 \
#     bash launch_v7farm.sh
#
#   # FULL RAMP to quota in all three regions
#   MODE=v7farm BOXES_USE2=31 BOXES_USE1=18 BOXES_USW2=16 GAMES_PER_BOX=15385 \
#     SKIP_PACK=1 bash launch_v7farm.sh
#
# Differences from launch_c4b.sh, all from POSTMORTEM_RUN1.md:
#   * ONE `run-instances --count N` per region, and the three regions launch
#     CONCURRENTLY in background subshells. farm1 launched regions sequentially
#     and serialised per-box calls: us-east-2 was READY at 00:55 and us-west-2
#     not until 02:15, so ~27% of wall-clock had no fleet (fix 5).
#   * PREFIX_PER_INSTANCE=1: the box appends its own instance id to S3_PREFIX,
#     so one shared user-data blob still yields unique prefixes (fix 3).
#   * No AZ pin. farm1 pinned the cheapest AZ, put 30 of 31 boxes in us-east-2c,
#     and lost all 31 in a 5-second reclaim window (fix 5).
#   * m7a first: +13% over c7a at identical vCPU; c6a dropped (-15..23% outlier).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_CODE="${S3_CODE:-v7/farm2/code}"
S3_RUN="${S3_RUN:-v7/farm2}"
MODE="${MODE:-v7farm}"
UD_MAX="${UD_MAX:-15360}"

# teacher config -- the campaign's whole point, so it is explicit here
FARM_SEARCH_MS="${FARM_SEARCH_MS:-50}"
FARM_WORLDS="${FARM_WORLDS:-2}"
TIMEOUT_S="${TIMEOUT_S:-300}"
BATCH_GAMES="${BATCH_GAMES:-1500}"
LANES_PER_VCPU="${LANES_PER_VCPU:-4}"
LANES_PER_SERVER="${LANES_PER_SERVER:-6}"
GAMES_PER_BOX="${GAMES_PER_BOX:-0}"
RUNGS="${RUNGS:-64 96 128}"
RUNG_SECONDS="${RUNG_SECONDS:-1500}"
WARM_SECONDS="${WARM_SECONDS:-300}"

# Spot vCPU quota is PER REGION -- that is the only reason this is a three-region
# run at all. 16 vCPU/box: use2 ~496 -> 31, use1 300 -> 18, usw2 256 -> 16.
BOXES_USE2="${BOXES_USE2:-0}"
BOXES_USE1="${BOXES_USE1:-0}"
BOXES_USW2="${BOXES_USW2:-0}"

# BUILD_ENGINE=1 makes every box rebuild poke-engine from the shipped source and
# record ENGINE_SHA into the run prefix. ENGINE_SHA is resolved HERE, at pack
# time, from the tree actually being shipped -- so a merge-train validation run
# is provably tied to the merged commit rather than to whatever the AMI baked.
BUILD_ENGINE="${BUILD_ENGINE:-0}"
ENGINE_SHA="${ENGINE_SHA:-$(git -C "$(dirname "$HERE")/../../poke-engine" rev-parse --short HEAD 2>/dev/null || echo unknown)}"

GEN_TYPES="${GEN_TYPES:-m7a.4xlarge m6a.4xlarge r7a.4xlarge c7a.4xlarge}"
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
region_boxes() { case "$1" in
  us-east-1) echo "$BOXES_USE1" ;;
  us-east-2) echo "$BOXES_USE2" ;;
  us-west-2) echo "$BOXES_USW2" ;;
esac; }

TS="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_TAG="${RUN_TAG:-$TS}"
SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

if [ "${SKIP_PACK:-0}" != "1" ]; then
  S3_BUCKET="$BUCKET" S3_CODE="$S3_CODE" bash "$HERE/pack_code_rl.sh"
fi
$AWS s3 cp "$HERE/bootstrap_rl.sh" "s3://$BUCKET/$S3_CODE/bootstrap_rl.sh"

AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)
BUCKET_REGION=$($AWS s3api get-bucket-location --bucket "$BUCKET" \
  --query 'LocationConstraint' --output text 2>/dev/null || echo None)
[ "$BUCKET_REGION" = "None" ] && BUCKET_REGION=us-east-1

# ONE user-data blob for the whole run: every box derives its own unique
# S3_PREFIX from its instance id, so nothing here needs to be per-box.
UD="$SCRATCH/ud.sh"
cat > "$UD" <<STUBEOF
#!/bin/bash
export AWS_ACCESS_KEY_ID=$AKID
export AWS_SECRET_ACCESS_KEY=$ASEC
export AWS_DEFAULT_REGION=$BUCKET_REGION
export S3_BUCKET=$BUCKET
export S3_CODE=$S3_CODE
export S3_RUN=$S3_RUN
export S3_PREFIX=$S3_RUN/boxes
export PREFIX_PER_INSTANCE=1
export MODE=$MODE
export TEACHER=1
export BOX_TAG=v7-$RUN_TAG
export FARM_SEARCH_MS=$FARM_SEARCH_MS
export FARM_WORLDS=$FARM_WORLDS
export TIMEOUT_S=$TIMEOUT_S
export BATCH_GAMES=$BATCH_GAMES
export LANES_PER_VCPU=$LANES_PER_VCPU
export LANES_PER_SERVER=$LANES_PER_SERVER
export GAMES_TARGET=$GAMES_PER_BOX
export RUNGS="$RUNGS"
export RUNG_SECONDS=$RUNG_SECONDS
export WARM_SECONDS=$WARM_SECONDS
export BUILD_ENGINE=$BUILD_ENGINE
export ENGINE_SHA=$ENGINE_SHA
exec > /root/stub.log 2>&1
set -x
for i in 1 2 3 4 5; do
  aws s3 cp "s3://\$S3_BUCKET/\$S3_CODE/bootstrap_rl.sh" /root/bootstrap_rl.sh && break
  sleep 10
done
if [ ! -s /root/bootstrap_rl.sh ]; then
  echo "STUB: could not fetch bootstrap_rl.sh" > /dev/console
  aws s3 cp /root/stub.log "s3://\$S3_BUCKET/\$S3_PREFIX/STUB_FAILED-\$(hostname).log" || true
  shutdown -h now
fi
bash /root/bootstrap_rl.sh
STUBEOF
SZ=$(wc -c < "$UD" | tr -d ' ')
[ "$SZ" -lt "$UD_MAX" ] || { echo "user-data $SZ B >= $UD_MAX" >&2; exit 1; }
echo "user-data: $SZ B (limit $UD_MAX)"

SPOT='--instance-market-options MarketType=spot,SpotOptions={SpotInstanceType=one-time}'

# One region's whole allocation in as few API calls as possible. Types are a
# CAPACITY LADDER: if m7a has no spot capacity we fall through rather than fail,
# and whatever we land on inherits the right lane count because density is a
# ratio of vCPU, not a constant.
launch_region() {   # $1=region  $2=count
  local rg="$1" want="$2" sg ami t got id n left
  [ "$want" -gt 0 ] || return 0
  sg=$(region_sg "$rg"); ami=$(region_ami "$rg")
  left="$want"
  for t in $GEN_TYPES; do
    [ "$left" -gt 0 ] || break
    got=$($AWS ec2 run-instances --region "$rg" --image-id "$ami" \
      --instance-type "$t" --count "$left" \
      --key-name pokebot --security-group-ids "$sg" \
      $SPOT \
      --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=80,VolumeType=gp3}' \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=v7-$RUN_TAG},{Key=Run,Value=$RUN_TAG}]" \
      --user-data "file://$UD" \
      --query 'Instances[].InstanceId' --output text 2>>"$SCRATCH/err-$rg") || got=""
    n=0
    for id in $got; do echo "$id $rg $t" >> "$SCRATCH/launched-$rg"; n=$((n + 1)); done
    [ "$n" -gt 0 ] && echo "  $rg: $n x $t"
    left=$((left - n))
  done
  if [ "$left" -gt 0 ]; then
    echo "  $rg: SHORT by $left of $want (spot capacity)"
    tail -3 "$SCRATCH/err-$rg" 2>/dev/null || true
  fi
}

echo "=== v7 farm launch  run=$RUN_TAG mode=$MODE teacher=${FARM_SEARCH_MS}ms/${FARM_WORLDS}w"
echo "    prefix s3://$BUCKET/$S3_RUN/boxes/<instance-id>/"
echo "    boxes: use2=$BOXES_USE2 use1=$BOXES_USE1 usw2=$BOXES_USW2  games/box=$GAMES_PER_BOX"

# CONCURRENTLY. Sequential region launches cost farm1 ~27% of its box-hours.
for rg in us-east-2 us-east-1 us-west-2; do
  launch_region "$rg" "$(region_boxes "$rg")" &
done
wait

cat "$SCRATCH"/launched-* 2>/dev/null | sort > "$HERE/.v7farm_instances_$RUN_TAG" || true
TOTAL=$(wc -l < "$HERE/.v7farm_instances_$RUN_TAG" | tr -d ' ')
echo
echo "launched   : $TOTAL instances"
echo "instances  : $HERE/.v7farm_instances_$RUN_TAG"
echo "run prefix : s3://$BUCKET/$S3_RUN/boxes/"
echo "markers    : READY / heartbeat.jsonl / DRAINED  (FAILED / WEDGED / FAILRATE / PAIR_COLLISION on trouble)"
[ "$TOTAL" -gt 0 ] || { echo "NOTHING LAUNCHED"; exit 1; }
