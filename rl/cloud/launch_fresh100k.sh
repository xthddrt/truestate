#!/bin/bash
# FRESH 100k generation run -- validates the MERGED poke-engine main.
#
#   bash truestate/rl/cloud/launch_fresh100k.sh
#   BOXES=30 bash truestate/rl/cloud/launch_fresh100k.sh    # ~1h instead of ~3h
#
# This is leg 1 of the two-consecutive-clean conformance gate, so two properties
# are non-negotiable and both are enforced here rather than trusted:
#
#   1. THE ENGINE IS BUILT FROM THE MERGED TREE, ON THE BOX. BUILD_ENGINE=1 and
#      ENGINE_SHA is resolved from the poke-engine checkout at pack time. There
#      is deliberately NO pin: pinning a prebuilt wheel is right when you are
#      reusing a gated engine and exactly wrong when the engine IS the thing
#      under test. Each box records ENGINE_SHA.json into its run prefix, so the
#      games are provably attributable to a commit afterwards.
#   2. A NEW, SEPARATE PREFIX. v7/fresh100k/ never touches v7/farm2/ or the
#      training corpus. The conformance sweep reads this prefix alone.
#
# Everything else is the corpus recipe from CONFIG.md, unchanged and explicit:
# v6ref_nopuct + sidecar, 50 ms x 2 worlds x 1 wave, argmax selection,
# 96 lanes/box (6 per vCPU) over 16 PS servers, DEBUG logging, m7a.4xlarge.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

BOXES="${BOXES:-10}"
GAMES="${GAMES:-100000}"
PER_BOX=$(( (GAMES + BOXES - 1) / BOXES ))

export S3_RUN="${S3_RUN:-v7/fresh100k}"
export S3_CODE="${S3_CODE:-v7/fresh100k/code}"
export MODE=v7farm
export BUILD_ENGINE=1

# The corpus density. launch_v7farm.sh defaults to 4 lanes/vCPU (64 lanes); the
# 1M corpus was generated at 6 (96 lanes) over 16 servers, and reproducing the
# recipe means reproducing the density -- it is part of the fingerprint.
export LANES_PER_VCPU="${LANES_PER_VCPU:-6}"
export LANES_PER_SERVER="${LANES_PER_SERVER:-6}"
export FARM_SEARCH_MS="${FARM_SEARCH_MS:-50}"
export FARM_WORLDS="${FARM_WORLDS:-2}"
export TIMEOUT_S="${TIMEOUT_S:-300}"
export BATCH_GAMES="${BATCH_GAMES:-1500}"
export GEN_TYPES="${GEN_TYPES:-m7a.4xlarge m6a.4xlarge r7a.4xlarge c7a.4xlarge}"

export BOXES_USE2="${BOXES_USE2:-$BOXES}"
export BOXES_USE1="${BOXES_USE1:-0}"
export BOXES_USW2="${BOXES_USW2:-0}"
export GAMES_PER_BOX="$PER_BOX"

ENGINE_SHA=$(git -C "$HERE/../../../poke-engine" rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY=$(git -C "$HERE/../../../poke-engine" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
export ENGINE_SHA
echo "=== fresh100k"
echo "    engine   : $ENGINE_SHA ($DIRTY dirty files)"
echo "    branch   : $(git -C "$HERE/../../../poke-engine" rev-parse --abbrev-ref HEAD 2>/dev/null)"
echo "    prefix   : s3://${S3_BUCKET:-pokebot-valuenet-389825051723}/$S3_RUN/"
echo "    fleet    : $BOXES boxes x $PER_BOX games = $((BOXES * PER_BOX))"
echo "    density  : $((LANES_PER_VCPU * 16)) lanes/box, ${FARM_SEARCH_MS}ms x ${FARM_WORLDS} worlds"
if [ "$DIRTY" != "0" ]; then
  echo "    WARNING: poke-engine tree is DIRTY -- a validation run should be on a clean merge"
fi

bash "$HERE/launch_v7farm.sh"
