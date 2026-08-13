#!/bin/bash
# C4a: ONE m7a.4xlarge that ramps net-vs-net generation through a lane-density
# ladder and writes games/hour + p95 + RSS/lane at each rung to S3, then
# self-terminates.
#
#   bash launch_c4a.sh
#   RUNGS="96 128 160 192" RUNG_SECONDS=1200 WARM_SECONDS=300 bash launch_c4a.sh
#   SKIP_PACK=1 bash launch_c4a.sh          # reuse the uploaded code.tar.gz
#   ONDEMAND=1 bash launch_c4a.sh           # skip the spot ladder entirely
#
# Result: s3://<bucket>/truestate/rl1/c4a/<box>-<ts>/c4a_result.json
#
# USER-DATA IS A STUB, not the bootstrap itself. EC2 caps user-data at 16 KB and
# bootstrap_rl.sh is ~19 KB, so inlining it made EVERY run-instances call fail
# with a ValidationError that the old `2>/dev/null` swallowed -- across every
# instance type and both markets, presenting exactly like a capacity shortage
# and costing three launch attempts. The stub fetches the bootstrap from S3, so
# the bootstrap can grow without limit and the launch failure mode stays honest.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_CODE="${S3_CODE:-truestate/rl1}"
# us-east-1 ONLY: us-east-2 stays reserved. AMI is the us-east-1 copy of the
# baked ladder image (DATA_GENERATION.md's table).
REGION=us-east-1
SG="${SG:-sg-095f0d0b0b2e3bf03}"
AMI="${AMI:-ami-09e41b4da286f446c}"
# m7a, not c7a: farm1 measured m7a +13% at the same vCPU and the box is
# memory-shaped (2 torch processes per lane). c6a is banned (-15..-23%).
# All 16-vCPU first so the density result stays comparable across whichever
# type wins the capacity race; r7a is 128 GiB, which only helps a memory-bound
# workload. c7a last (farm1: m7a beat it +13%); m7a.8xlarge is a 32-vCPU last
# resort and rung_stat records vcpu so it can be normalised.
TYPES="${TYPES:-m7a.4xlarge m6a.4xlarge r7a.4xlarge c7a.4xlarge m7a.8xlarge}"
RUNGS="${RUNGS:-96 128 160 192}"
RUNG_SECONDS="${RUNG_SECONDS:-1200}"
WARM_SECONDS="${WARM_SECONDS:-300}"
LANES_PER_SERVER="${LANES_PER_SERVER:-6}"
UD_MAX="${UD_MAX:-15360}"          # hard ceiling, well under EC2's 16384

LAUNCH_TS="$(date -u +%Y%m%dT%H%M%SZ)"
BOX="c4a-$LAUNCH_TS"
S3_PREFIX="truestate/rl1/c4a/$BOX"

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

if [ "${SKIP_PACK:-0}" != "1" ]; then
  S3_BUCKET="$BUCKET" S3_CODE="$S3_CODE" bash "$HERE/pack_code_rl.sh"
fi

# the bootstrap ships as its own object, ALWAYS (it changes independently of the
# code tarball, and a stale one here is a silent rerun of an old experiment)
$AWS s3 cp "$HERE/bootstrap_rl.sh" "s3://$BUCKET/$S3_CODE/bootstrap_rl.sh"

AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)
# The box may land in ANY of $REGIONS now, so the stub's default region must be
# the BUCKET's, not the instance's -- every AWS call the box makes is S3.
BUCKET_REGION=$($AWS s3api get-bucket-location --bucket "$BUCKET" \
  --query 'LocationConstraint' --output text 2>/dev/null || echo None)
[ "$BUCKET_REGION" = "None" ] && BUCKET_REGION=us-east-1
echo "bucket region: $BUCKET_REGION"
UD="$SCRATCH/ud-c4a.sh"
cat > "$UD" <<STUBEOF
#!/bin/bash
export AWS_ACCESS_KEY_ID=$AKID
export AWS_SECRET_ACCESS_KEY=$ASEC
export AWS_DEFAULT_REGION=$BUCKET_REGION
export S3_BUCKET=$BUCKET
export S3_CODE=$S3_CODE
export S3_PREFIX=$S3_PREFIX
export MODE=c4a
export RUNGS='$RUNGS'
export RUNG_SECONDS=$RUNG_SECONDS
export WARM_SECONDS=$WARM_SECONDS
export LANES_PER_SERVER=$LANES_PER_SERVER
export FARM_TS_TEMP=1.0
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

UD_SIZE=$(wc -c < "$UD" | tr -d ' ')
echo "user-data: $UD_SIZE bytes (ceiling $UD_MAX, EC2 hard limit 16384)"
[ "$UD_SIZE" -lt "$UD_MAX" ] || {
  echo "REFUSING: user-data $UD_SIZE B >= $UD_MAX B. Keep the STUB small --" >&2
  echo "put new logic in bootstrap_rl.sh (fetched from S3), not in the stub." >&2
  exit 1; }

# SPOT, with breadth instead of avoidance (Sally 2026-08-11): a reclaim costs
# ~20 min and ~$0.10, and completed rungs are already in S3, so the answer to a
# reclaim is "relaunch the missing rungs", not "pay for on-demand". Breadth =
# many 16-vCPU types x three regions. us-east-2 is the biggest pool (496 spot
# vCPU) and is fair game while the conformance loop is paused.
# stderr is CAPTURED and printed on total failure -- swallowing it is what made
# a 16 KB ValidationError look like a capacity shortage and cost three attempts.
REGIONS="${REGIONS:-us-east-1 us-east-2 us-west-2}"
region_sg() { case "$1" in
  us-east-1) echo sg-095f0d0b0b2e3bf03 ;;
  us-east-2) echo sg-024075dbfb3236454 ;;
  us-west-2) echo sg-06f5f185337f11a7f ;;
esac; }
# us-east-2 runs the TORCH-BAKED image (bake_torch_ami.sh, 2026-08-11): torch
# 2.5.1+cpu already in /opt/venv, so boxes skip the ~4 min pip install and carry
# 4 min less reclaim exposure each. The bootstrap still runs the install line --
# pip reports "already satisfied" instantly -- so an unbaked region still works.
# Bake+copy to the other regions when they become primary.
region_ami() { case "$1" in
  us-east-1) echo ami-09e41b4da286f446c ;;
  us-east-2) echo "${BAKED_AMI_USE2:-ami-0a31e8ebaa0595a73}" ;;
  us-west-2) echo ami-090bdb6d8c1222525 ;;
esac; }

ERRF="$SCRATCH/run-instances.err"
: > "$ERRF"
SPOT='--instance-market-options MarketType=spot,SpotOptions={SpotInstanceType=one-time}'
MARKET="$SPOT"
[ "${ONDEMAND:-0}" = "1" ] && MARKET=""

launch() {
  local tag="$1" ud="$2" id="" attempt rg sg ami t
  for attempt in 1 2; do
    for rg in $REGIONS; do
      sg=$(region_sg "$rg"); ami=$(region_ami "$rg")
      [ -n "$sg" ] && [ -n "$ami" ] || continue
      for t in $TYPES; do
        id=$($AWS ec2 run-instances --region "$rg" --image-id "$ami" \
          --instance-type "$t" --key-name pokebot --security-group-ids "$sg" \
          $MARKET \
          --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=60,VolumeType=gp3}' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$tag}]" \
          --user-data "file://$ud" \
          --query 'Instances[0].InstanceId' --output text 2>>"$ERRF")
        if [ -n "$id" ] && [ "$id" != "None" ]; then
          echo "$id $rg $t"; return 0
        fi
        echo "  miss: $rg $t" >&2
        sleep 4
      done
    done
    sleep 30
  done
  return 1
}

RESULT=$(launch "$BOX" "$UD") || {
  echo "SPOT MISS across ALL regions ($REGIONS) and types ($TYPES)." >&2
  echo "Not falling back to on-demand -- that is Sally's call." >&2
  echo "run-instances stderr:" >&2; tail -20 "$ERRF" >&2
  exit 1; }
ID=$(echo "$RESULT" | cut -d' ' -f1)
REGION=$(echo "$RESULT" | cut -d' ' -f2)
ITYPE=$(echo "$RESULT" | cut -d' ' -f3)

echo "region     : $REGION"
echo "type       : $ITYPE"
echo "instance   : $ID"
echo "prefix     : s3://$BUCKET/$S3_PREFIX/"
echo "result     : s3://$BUCKET/$S3_PREFIX/c4a_result.json"
echo "heartbeat  : s3://$BUCKET/$S3_PREFIX/heartbeat.jsonl"
echo "$ID" > "$HERE/.c4a_instance"
echo "$S3_PREFIX" > "$HERE/.c4a_prefix"
