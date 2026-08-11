#!/bin/bash
# Watch the three ablation training runs. Like round_supervisor.sh, this exits
# when something needs attention rather than looping forever, so the exit IS
# the notification.
#
# Stall detection matters more than completion here: a CPU training run that
# dies (OOM on the 32M-row pool, spot reclaim, a torch crash) leaves the marker
# absent forever and would otherwise look identical to "still training".
#
# Exit codes: 0 = all runs finished, 20 = stalled/died, 30 = canary gate failed.
set -uo pipefail
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="pokebot-valuenet-389825051723"
S3AB="truestate/ablation1"
RUNS="${RUNS:-g100k g250k g500k}"
STALL_MIN="${STALL_MIN:-40}"     # no new checkpoint sync AND no box = dead

log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
log "training watchdog up: watching $RUNS"

# the launcher gates on this; surface a failed gate immediately
if $AWS s3 ls "s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED" >/dev/null 2>&1; then
  log "CANARY/QUALITY GATE FAILED — training will not start"; exit 30
fi

last_progress=$(date -u +%s); last_sig=""
while true; do
  done_n=0; pending=""
  for r in $RUNS; do
    if $AWS s3 ls "s3://$BUCKET/$S3AB/TRAIN_DONE_$r" >/dev/null 2>&1; then
      done_n=$((done_n + 1))
    else
      pending="$pending $r"
    fi
  done
  if [ "$done_n" -eq "$(echo $RUNS | wc -w | tr -d ' ')" ]; then
    log "ALL TRAINING RUNS COMPLETE"; exit 0
  fi

  # runs are spread one-per-region to fit each region's on-demand quota
  boxes=0
  for r in us-east-2 us-east-1 us-west-2; do
    n=$($AWS ec2 describe-instances --region $r \
      --filters "Name=tag:Name,Values=ts-ablation-*" "Name=instance-state-name,Values=running,pending" \
      --query 'length(Reservations[].Instances[])' --output text 2>/dev/null)
    boxes=$((boxes + ${n:-0}))
  done

  # Progress = the runs/ listing (checkpoint syncs) PLUS the size of each
  # train.log, which the heartbeat grows every 200 batches. Checkpoints only
  # land between epochs, so with 1 epoch they would never move and a genuine
  # stall would be indistinguishable from normal running.
  sig=$( { $AWS s3 ls "s3://$BUCKET/$S3AB/runs/" --recursive 2>/dev/null; } | cksum)
  now=$(date -u +%s)
  [ "$sig" != "$last_sig" ] && { last_sig="$sig"; last_progress=$now; }
  idle=$(( (now - last_progress) / 60 ))

  if [ "${boxes:-0}" -eq 0 ] && [ "$done_n" -gt 0 ] && [ "$idle" -ge 10 ]; then
    log "runs still pending ($pending) but NO boxes alive — died or reclaimed"; exit 20
  fi
  if [ "$idle" -ge "$STALL_MIN" ]; then
    log "STALL: no checkpoint progress for ${idle}m (boxes=$boxes, pending:$pending)"; exit 20
  fi
  if [ $(( (now - last_progress) % 1800 )) -lt 60 ]; then
    log "alive: done=$done_n boxes=$boxes idle=${idle}m pending:$pending"
  fi
  sleep 60
done
