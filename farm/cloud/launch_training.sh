#!/bin/bash
# Launch the three data-scaling training runs once the harvest box publishes
# ABLATION_HARVEST_DONE. Split out of ablation_orchestrator.sh so the boxes can
# be resized without editing a script bash is mid-way through executing.
#
# Sizing (Sally 2026-08-09: "use a good number of the available cpu, done asap"):
# the runs are independent, so they go WIDE in parallel rather than queueing.
# Two distinct bottlenecks, both fed:
#   * row encoding -- pure Python, per sample, ~30M rows for the big pool.
#     Fed by DataLoader workers (~half the vCPUs).
#   * the 3.4M-param model itself -- fed by torch threads (the other half).
# Memory is the real ceiling: read_shards holds every row as a Python dict, so
# the big pool wants a memory-optimised box, not just a wide one.
set -uo pipefail
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="pokebot-valuenet-389825051723"
REGION="${REGION:-us-east-2}"
SG=sg-024075dbfb3236454
# Deep Learning AMI: NVIDIA drivers + CUDA + PyTorch 2.11 preinstalled. Our own
# baked AMI is a plain AL2023 CPU build, so torch.cuda.is_available() would be
# False on a GPU box and training would silently fall back to CPU (6-24 h).
# This AMI has no /opt/venv -- its torch lives in a system python.
# back to the CPU AMI: the account's GPU (G/VT) vCPU limit is 0 and the CLI
# user cannot request an increase, so a GPU box cannot be launched at all.
AMI=ami-0287b59d88f3fe375
S3AB="truestate/ablation1"
AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)

POOL_100="$(seq 1 13 | tr '\n' ' ')"    # 126,788 games
POOL_250="$(seq 1 33 | tr '\n' ' ')"    # 309,455 games
POOL_500="$(seq 1 61 | tr '\n' ' ')"    # 438,382 games
VAL_BOXES="62 63 64 65"                 #  11,517 games, disjoint

log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }

log "waiting for ABLATION_HARVEST_DONE..."
while true; do
  $AWS s3 ls "s3://$BUCKET/$S3AB/ABLATION_HARVEST_DONE" >/dev/null 2>&1 && break
  $AWS s3 ls "s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED" >/dev/null 2>&1 \
    && { log "FATAL: harvest canary failed — s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED"; exit 1; }
  sleep 120
done
log "harvest done — launching training"

# GPU spot pools are shallow and these runs are ~1 h, so an on-demand fallback
# costs a few dollars and removes the stall risk entirely.
# ON-DEMAND, not spot (Sally 2026-08-10): a reclaim partway through a 3 h run
# throws the whole run away, and these are single-shot runs with no checkpoint
# resume. Empty MARKET => on-demand.
MARKET="${MARKET-}"
region_cfg() {  # $1 = region -> sets RSG / RAMI
  case "$1" in
    us-east-2) RSG=sg-024075dbfb3236454; RAMI=ami-0287b59d88f3fe375 ;;
    us-east-1) RSG=sg-095f0d0b0b2e3bf03; RAMI=ami-09e41b4da286f446c ;;
    us-west-2) RSG=sg-06f5f185337f11a7f; RAMI=ami-090bdb6d8c1222525 ;;
    *) echo "no config for $1" >&2; return 1 ;;
  esac
}

launch() {  # $1 tag, $2 type list, $3 user-data file, $4 region
  local id="" t a reg="${4:-$REGION}"
  region_cfg "$reg" || return 1
  for t in $2; do
    for a in 1 2 3; do
      id=$($AWS ec2 run-instances --region $reg --image-id $RAMI \
        --instance-type "$t" --key-name pokebot --security-group-ids $RSG \
        ${MARKET:+--instance-market-options "$MARKET"} \
        --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=400,VolumeType=gp3}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$1}]" \
        --user-data "file://$3" --query 'Instances[0].InstanceId' --output text 2>/dev/null)
      [ -n "$id" ] && [ "$id" != "None" ] && { echo "$id ($t in $reg)"; return 0; }
      sleep 20
    done
  done
  return 1
}

train_box() {  # $1 name, $2 pool, $3 types, $4 torch-threads, $5 dl-workers, $6 region
  local UD=$(mktemp -d)/ud-$1.sh
  cat > "$UD" <<EOF
#!/bin/bash
set -x
export AWS_ACCESS_KEY_ID=$AKID AWS_SECRET_ACCESS_KEY=$ASEC AWS_DEFAULT_REGION=$REGION
cd /opt
aws s3 cp s3://$BUCKET/$S3AB/trainer.tar.gz - | tar xz
# DLAMI ships torch already; just find the interpreter that has it
/opt/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
PY=/opt/venv/bin/python
# AL2023 ships a 1024 fd soft limit; torch shares worker tensors via file
# descriptors, so shard encoding is fd-hungry even after stacking per shard.
ulimit -n 65535 || true
# shard filenames collide across boxes -> one subdir per box, trainer gets a glob
for n in $2; do aws s3 sync s3://$BUCKET/$S3AB/shards/box-\$n/ /opt/pool/box-\$n/ --quiet; done
for n in $VAL_BOXES; do aws s3 sync s3://$BUCKET/$S3AB/shards/box-\$n/ /opt/val/box-\$n/ --quiet; done
# ship the heartbeat every 2 min (not just checkpoints every 10) so a stall is
# visible in S3 within minutes instead of needing an ssh session
( while true; do sleep 120; \
    aws s3 cp /opt/train.log s3://$BUCKET/$S3AB/runs/$1/train.log --quiet 2>/dev/null; \
    aws s3 sync /opt/runs s3://$BUCKET/$S3AB/runs/$1/ --quiet; done ) &
"\$PY" /opt/truestate/train.py \
  --shards '/opt/pool/*/*.jsonl.gz' --val-dir '/opt/val/*/*.jsonl.gz' \
  --epochs 1 --batch-size 512 --threads $4 --num-workers $5 --device auto --out /opt/runs \
  > /opt/train.log 2>&1
aws s3 sync /opt/runs s3://$BUCKET/$S3AB/runs/$1/ --quiet
aws s3 cp /opt/train.log s3://$BUCKET/$S3AB/runs/$1/train.log
# always ship the machine-level evidence: run 1 self-terminated with a 0-byte
# train.log and nothing else, which made the failure undiagnosable after the
# box was gone (OOM kills leave nothing in the redirected log)
dmesg | tail -50 > /opt/dmesg.txt 2>/dev/null
cp /var/log/cloud-init-output.log /opt/cloudinit.log 2>/dev/null
aws s3 cp /opt/dmesg.txt s3://$BUCKET/$S3AB/runs/$1/dmesg.txt --quiet
aws s3 cp /opt/cloudinit.log s3://$BUCKET/$S3AB/runs/$1/cloudinit.log --quiet
free -g > /opt/mem.txt 2>/dev/null; aws s3 cp /opt/mem.txt s3://$BUCKET/$S3AB/runs/$1/mem.txt --quiet
# only claim DONE if a checkpoint actually exists
if [ -f /opt/runs/ckpt.pt ]; then
  aws s3 cp /opt/train.log s3://$BUCKET/$S3AB/TRAIN_DONE_$1
else
  aws s3 cp /opt/train.log s3://$BUCKET/$S3AB/TRAIN_FAILED_$1
fi
shutdown -h now
EOF
  local id=$(launch "ts-ablation-$1" "$3" "$UD" "${6:-$REGION}") \
    || { log "FATAL: $1 launch failed"; return 1; }
  log "train box $1: $id"
}

#          name    pool         instance types (fallback order)                       thr  workers
# GPU boxes. RAM still matters -- encoded tensors are 4.98 GB per million rows
# (measured), so g500k's 33M rows need ~165 GB resident: g6.12xlarge has 192 GB.
# Smaller pools fit the cheaper 2xlarge/8xlarge tiers.
# 1 epoch (Sally 2026-08-10). Sized for the measured 4.98 GB/M-row encoded
# footprint, and kept inside one region so the round-8 sweeps get the others.
# One run per region, each sized to that region's ON-DEMAND vCPU quota
# (us-east-2 64, us-east-1 32, us-west-2 32). Memory from the measured
# 4.98 GB per million encoded rows; every box has >2x headroom.
#         name    pool          types (64 or 32 vCPU)                thr wk  region
train_box g500k "$POOL_500" "r7a.16xlarge r6a.16xlarge m7a.16xlarge" 64 16 us-east-2  # 33.0M rows ~165 GB / 512 GB
train_box g250k "$POOL_250" "r7a.8xlarge r6a.8xlarge m7a.8xlarge"    32 12 us-east-1  # 22.3M rows ~111 GB / 256 GB
train_box g100k "$POOL_100" "r7a.8xlarge r6a.8xlarge m7a.8xlarge"    32 12 us-west-2  #  9.1M rows  ~45 GB / 256 GB
log "all three launched; results -> s3://$BUCKET/$S3AB/runs/"
