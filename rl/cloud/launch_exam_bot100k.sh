#!/bin/bash
# FINAL EXAM, bot side -- 100,020 bot-vs-bot games on the FINAL merged engine.
#
#   bash truestate/rl/cloud/launch_exam_bot100k.sh
#
# Leg 1 of the conformance gate if clean, so the record has to stand on its own.
# Provenance is enforced, not asserted:
#
#   * ENGINE BUILT ON-BOX FROM THE PACK-TIME TREE. BUILD_ENGINE=1, no pin -- a
#     pinned wheel is right when reusing a gated engine and exactly wrong when
#     the engine IS the subject. Each box publishes ENGINE_SHA.json into its own
#     run prefix only AFTER a successful build, so the attestation cannot exist
#     for a box that fell back to the AMI's stale wheel.
#   * RUN_CONFIG.json is written to the run prefix at LAUNCH time, from the tree
#     actually shipped: SHA, branch, dirty count, recipe, fleet shape. The gate
#     record should not depend on anyone's memory of what was run.
#   * A DISTINCT PREFIX. v7/exam_bot100k/ -- v7/fresh100k/ already holds the 89k
#     validation corpus and v7/farm2/ holds the training corpus. No mixing, ever.
#
# THE CAP IS ENFORCED ON THE BOX, NOT BY A WATCHER. bootstrap_rl.sh:758-763
# breaks its batch loop at G >= GAMES_TARGET and TRIMS the final batch
# (N = GAMES_TARGET - G), so each box lands exactly on its quota, drains, and
# shuts itself down. 30 x 3,334 = 100,020. This is the original farm design and
# it self-limits; the fresh100k overshoot happened because that run was capped by
# a MONITOR, and monitors notify -- they do not act.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/../../.."
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"

BOXES="${BOXES:-30}"
GAMES="${GAMES:-100000}"
PER_BOX=$(( (GAMES + BOXES - 1) / BOXES ))

TS="$(date -u +%Y%m%dT%H%M%SZ)"
export RUN_TAG="exambot100k-$TS"      # instance tag becomes v7-$RUN_TAG --
                                      # teardown scopes to THIS run and cannot
                                      # touch the v7-census box also in us-east-2
export S3_RUN="${S3_RUN:-v7/exam_bot100k}"
export S3_CODE="${S3_CODE:-v7/exam_bot100k/code}"
export MODE=v7farm
export BUILD_ENGINE=1

# The corpus recipe, unchanged and explicit (CONFIG.md fingerprint).
export LANES_PER_VCPU="${LANES_PER_VCPU:-6}"     # 96 lanes on 16 vCPU
export LANES_PER_SERVER="${LANES_PER_SERVER:-6}" # -> 16 PS servers
export FARM_SEARCH_MS="${FARM_SEARCH_MS:-50}"
export FARM_WORLDS="${FARM_WORLDS:-2}"
export TIMEOUT_S="${TIMEOUT_S:-300}"
export BATCH_GAMES="${BATCH_GAMES:-1500}"
export GEN_TYPES="${GEN_TYPES:-m7a.4xlarge m6a.4xlarge r7a.4xlarge c7a.4xlarge}"
export BOXES_USE2="${BOXES_USE2:-$BOXES}"
export BOXES_USE1=0
export BOXES_USW2=0
export GAMES_PER_BOX="$PER_BOX"

ENGINE_SHA=$(git -C "$ROOT/poke-engine" rev-parse --short HEAD)
ENGINE_FULL=$(git -C "$ROOT/poke-engine" rev-parse HEAD)
BRANCH=$(git -C "$ROOT/poke-engine" rev-parse --abbrev-ref HEAD)
DIRTY=$(git -C "$ROOT/poke-engine" status --porcelain | wc -l | tr -d ' ')
export ENGINE_SHA

echo "=== EXAM (bot side)"
echo "    engine : $ENGINE_SHA ($BRANCH, $DIRTY dirty)"
echo "    prefix : s3://$BUCKET/$S3_RUN/"
echo "    tag    : v7-$RUN_TAG   (census box is v7-census -- scope teardown to this tag)"
echo "    fleet  : $BOXES x $PER_BOX = $((BOXES * PER_BOX)) games, self-stopping on GAMES_TARGET"
echo "    recipe : $((LANES_PER_VCPU * 16)) lanes, ${FARM_SEARCH_MS}ms x ${FARM_WORLDS} worlds"

# A validation run on a dirty tree proves nothing about any commit. Refuse.
if [ "$DIRTY" != "0" ]; then
  echo "REFUSING: poke-engine has $DIRTY uncommitted changes -- a gate-grade run must be on a clean commit" >&2
  exit 1
fi

cat > /tmp/RUN_CONFIG.json <<EOF
{
  "run_tag": "$RUN_TAG",
  "purpose": "final exam bot-vs-bot 100k -- leg 1 of the conformance gate",
  "engine_sha": "$ENGINE_FULL",
  "engine_sha_short": "$ENGINE_SHA",
  "engine_branch": "$BRANCH",
  "engine_dirty_files": $DIRTY,
  "engine_build": "on-box from shipped source (BUILD_ENGINE=1), no pin",
  "boxes": $BOXES,
  "games_per_box": $PER_BOX,
  "games_total": $((BOXES * PER_BOX)),
  "cap": "on-box GAMES_TARGET self-stop (bootstrap_rl.sh:758-763)",
  "fingerprint": "v6ref_nopuct+sidecar/50ms/2worlds/1wave/argmax/tera0.001-0.3333/96lanes/engine$ENGINE_SHA",
  "prefix": "s3://$BUCKET/$S3_RUN/",
  "instance_tag": "v7-$RUN_TAG",
  "launched_utc": "$(date -u +%FT%TZ)"
}
EOF
$AWS s3 cp /tmp/RUN_CONFIG.json "s3://$BUCKET/$S3_RUN/RUN_CONFIG.json"
echo "    provenance -> s3://$BUCKET/$S3_RUN/RUN_CONFIG.json"

bash "$HERE/launch_v7farm.sh"
