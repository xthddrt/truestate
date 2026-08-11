#!/bin/bash
# Start a local Pokemon Showdown server for the teacher-game farm.
#
#   ./server.sh [PORT]            # foreground
#   FARM_PORT=8123 ./server.sh    # same, via env
#
# --no-security turns on nothrottle + noguestsecurity + noipchecks
# (pokemon-showdown/server/config-loader.ts:35), which is what lets the
# foul-play accounts log in without passwords and without the chat throttle.
set -euo pipefail

# The farm generates TRAINING data, so it runs the LATEST upstream Showdown
# (Sally 2026-08-09: teams must come from the newest randbats generator).
# `pokemon-showdown/` stays pinned as the conformance loop's ground truth --
# swapping it mid-campaign would make version skew look like engine findings.
# Cloud boxes get the latest checkout unpacked AS `/opt/pokemon-showdown`
# (cloud/pack_code.sh renames it), so this default is the local mirror of that.
PS_DIR="${PS_DIR:-/Users/sallyliu/pokemon-fast-bot/pokemon-showdown-latest}"
PORT="${1:-${FARM_PORT:-8000}}"

# node is not on the default PATH on this Mac
if ! command -v node >/dev/null 2>&1; then
  for cand in /Users/sallyliu/.local/node/bin /opt/homebrew/bin /usr/local/bin; do
    [ -x "$cand/node" ] && export PATH="$cand:$PATH" && break
  done
fi
command -v node >/dev/null 2>&1 || { echo "server.sh: no node on PATH" >&2; exit 1; }

# the repo needs config/config.js; seed it from the example on a fresh checkout
if [ ! -f "$PS_DIR/config/config.js" ]; then
  cp "$PS_DIR/config/config-example.js" "$PS_DIR/config/config.js"
  echo "server.sh: seeded config/config.js from config-example.js" >&2
fi

cd "$PS_DIR"
exec node ./pokemon-showdown start --no-security "$PORT"
