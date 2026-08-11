#!/bin/bash
# Teacher-farm supervisor (Sally's requirement 2026-08-09): poll every 60 s,
# relaunch any spot-reclaimed box immediately so data generation resumes ASAP.
# A box is DONE when it uploads box-<n>/BOX_DONE; done boxes are never
# relaunched. Exits when every box is done (fleet target reached).
#
#   BOXES=48 LANES_PER_BOX=96 GAMES_PER_BOX=10420 bash farm_supervisor.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="pokebot-valuenet-389825051723"
S3_FLEET="truestate/farm1"
REGIONS="us-east-2 us-east-1 us-west-2"
BOXES="${BOXES:?}"
LANES_PER_BOX="${LANES_PER_BOX:?}"
GAMES_PER_BOX="${GAMES_PER_BOX:?}"

# a reclaimed box relaunches in its home region (quota is per-region)
region_of() {  # $1 = box number
  # boxes are allocated per region by quota (spot vCPU is a PER-REGION limit):
  # us-east-2 ~496 vCPU -> 1-31, us-east-1 300 -> 32-40 + 49-57,
  # us-west-2 256 -> 41-48 + 58-65. A reclaimed box must relaunch in ITS region
  # or it lands where there is no headroom and fails forever.
  if   [ "$1" -le 31 ]; then echo us-east-2
  elif [ "$1" -le 40 ]; then echo us-east-1
  elif [ "$1" -le 48 ]; then echo us-west-2
  elif [ "$1" -le 57 ]; then echo us-east-1
  else echo us-west-2; fi
}

tick=0; last_games=-1; stall=0
echo "farm_supervisor up: $BOXES boxes x $LANES_PER_BOX lanes, $GAMES_PER_BOX games/box"
while true; do
  tick=$((tick+1))
  # live boxes by tag, across all fleet regions
  # The `Tags[?Key==`Name`]|[][0].Value` form silently returns EMPTY (the pipe
  # flattens across instances, then [0] takes one element of THAT). It has to be
  # wrapped per instance: `[Tags[?Key==`Name`]|[0].Value]`. With the empty form
  # every box read as missing and the fleet relaunched every 60 s.
  live=$(for r in $REGIONS; do $AWS ec2 describe-instances --region $r \
    --filters "Name=tag:Name,Values=tsfarm-*" "Name=instance-state-name,Values=running,pending" \
    --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value]' --output text 2>/dev/null; done | tr '\t' '\n' | sort -u)
  done_n=0; missing=()
  for n in $(seq 1 "$BOXES"); do
    if $AWS s3 ls "s3://$BUCKET/$S3_FLEET/box-$n/BOX_DONE" >/dev/null 2>&1; then
      done_n=$((done_n+1)); continue
    fi
    # tag is `tsfarm-box-<n>` (launch_fleet.sh). Matching `tsfarm-<n>` never hits,
    # so every box read as missing and the supervisor relaunched the whole fleet
    # every 60 s -- caught at 49 live instances, only because the spot quota capped it.
    echo "$live" | grep -q "^tsfarm-box-$n$" || missing+=("$n")
  done
  if [ "$done_n" -ge "$BOXES" ]; then
    echo "ALL $BOXES boxes done — fleet complete"; break
  fi
  for n in "${missing[@]:-}"; do
    [ -z "$n" ] && continue
    r=$(region_of "$n")
    echo "RELAUNCH box-$n in $r (reclaimed or failed) $(date -u +%H:%M:%SZ)"
    REGION="$r" ANY_AZ=1 BOXES_ONLY="$n" BOXES="$BOXES" LANES_PER_BOX="$LANES_PER_BOX" \
      GAMES_PER_BOX="$GAMES_PER_BOX" SKIP_PACK=1 \
      bash "$HERE/launch_fleet.sh" >/dev/null 2>&1 \
      && echo "  RELAUNCH OK box-$n" || echo "  RELAUNCH FAILED box-$n"
  done
  if [ $((tick % 10)) -eq 0 ]; then
    g=$($AWS s3 ls "s3://$BUCKET/$S3_FLEET/" --recursive 2>/dev/null | grep -c "manifest" )
    echo "heartbeat t$tick: done=$done_n/$BOXES, manifests=$g"
  fi
  sleep 60
done
