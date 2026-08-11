#!/bin/bash
# Drain the teacher farm at 500k games (Sally 2026-08-09: 500k is enough).
# /opt/DRAIN -> bootstrap.sh's watcher calls stop_farm, which pkills the lanes
# IMMEDIATELY (bootstrap.sh:240) -- it does NOT wait out the current game. So
# ~96 in-flight games per box are truncated. That is safe, not lossy: truncated
# games write rows but no manifest winner, harvest gives them win=null, and
# train.py's value loss masks win<0 (train.py:71) -- those rows still carry
# valid policy/opp labels. The box then syncs everything and self-terminates.
# Poll cheaply (per-box parallel key counts), drain once the target is crossed,
# then wait for every instance to actually go away before declaring done.
set -uo pipefail
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="pokebot-valuenet-389825051723"
TARGET=500000

count_games() {
  rm -rf /tmp/dcnt && mkdir -p /tmp/dcnt
  for n in $(seq 1 65); do
    ($AWS s3 ls "s3://$BUCKET/truestate/farm1/box-$n/farm/" --recursive 2>/dev/null \
       | grep -c "teams.json" > /tmp/dcnt/$n) &
    [ $((n % 16)) -eq 0 ] && wait
  done
  wait
  cat /tmp/dcnt/* 2>/dev/null | paste -sd+ - | bc
}

while true; do
  G=$(count_games)
  echo "[$(date -u +%H:%M:%SZ)] games=$G / $TARGET"
  [ "${G:-0}" -ge "$TARGET" ] && break
  sleep 60
done

echo "[$(date -u +%H:%M:%SZ)] TARGET REACHED at $G — draining all boxes"
while read -r ip; do
  [ -z "$ip" ] && continue
  ssh -i ~/.ssh/pokebot.pem -o StrictHostKeyChecking=no -o ConnectTimeout=8 \
      -o BatchMode=yes "ec2-user@$ip" 'sudo touch /opt/DRAIN' >/dev/null 2>&1 \
    && echo "  drained $ip" || echo "  UNREACHABLE $ip (will hard-terminate)" &
done < /tmp/fleet_ips.txt
wait

echo "[$(date -u +%H:%M:%SZ)] drain signalled; waiting for boxes to finish + self-terminate"
for i in $(seq 1 60); do   # up to 30 min: last games finish, then final S3 sync
  live=0
  for r in us-east-2 us-east-1 us-west-2; do
    c=$($AWS ec2 describe-instances --region $r \
        --filters "Name=tag:Name,Values=tsfarm-*" "Name=instance-state-name,Values=running,pending" \
        --query 'length(Reservations[].Instances[])' --output text 2>/dev/null)
    live=$((live + ${c:-0}))
  done
  echo "[$(date -u +%H:%M:%SZ)] still running: $live"
  [ "$live" -eq 0 ] && break
  sleep 30
done

# anything that ignored DRAIN (unreachable ssh) gets terminated outright --
# its finished games are already in S3; only an in-flight game is lost
for r in us-east-2 us-east-1 us-west-2; do
  ids=$($AWS ec2 describe-instances --region $r \
    --filters "Name=tag:Name,Values=tsfarm-*" "Name=instance-state-name,Values=running,pending" \
    --query 'Reservations[].Instances[].InstanceId' --output text 2>/dev/null)
  [ -n "$ids" ] && echo "$ids" | tr '\t' '\n' | \
    xargs $AWS ec2 terminate-instances --region "$r" --instance-ids >/dev/null 2>&1 \
    && echo "hard-terminated leftovers in $r"
done

FINAL=$(count_games)
echo "[$(date -u +%H:%M:%SZ)] FLEET STOPPED — final corpus: $FINAL games"
echo "$FINAL" > /tmp/final_game_count.txt
