#!/bin/bash
# End-to-end farm canary: start a local Showdown server, run LANES lanes
# until GAMES games are finished, tear the server down, and print the
# throughput numbers that size the 500k run.
#
#   ./canary.sh [OUT_DIR] [GAMES] [LANES] [PORT]
# defaults: OUT_DIR=/tmp/farm-canary GAMES=20 LANES=4 PORT=8123
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/tmp/farm-canary}"
GAMES="${2:-20}"
LANES="${3:-4}"
PORT="${4:-8123}"
FP_PY="${FARM_FP_PYTHON:-/Users/sallyliu/pokemon-fast-bot/foul-play/.venv/bin/python}"

rm -rf "$OUT"; mkdir -p "$OUT"
echo "canary: out=$OUT games=$GAMES lanes=$LANES port=$PORT"

"$HERE/server.sh" "$PORT" > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill -TERM "$SERVER_PID" 2>/dev/null
  pkill -f "pokemon-showdown start --no-security $PORT" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
}
trap cleanup EXIT

echo "canary: waiting for server on :$PORT ..."
for i in $(seq 1 120); do
  if grep -q "now listening on" "$OUT/server.log" 2>/dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "canary: server died"; tail -30 "$OUT/server.log"; exit 1
  fi
  sleep 1
done
grep -q "now listening on" "$OUT/server.log" || { echo "canary: server never listened"; tail -30 "$OUT/server.log"; exit 1; }
echo "canary: server up"

"$FP_PY" "$HERE/run_farm.py" --out "$OUT" --lanes "$LANES" --games "$GAMES" \
  --port "$PORT" --emit-rows-dir "$OUT/rows"
FARM_RC=$?

echo
echo "===== CANARY ACCEPTANCE ====="
MANIFEST_LINES=$(wc -l < "$OUT/manifest.jsonl" | tr -d ' ')
TEAMS_FILES=$(ls "$OUT"/*.teams.json 2>/dev/null | wc -l | tr -d ' ')
LOG_FILES=$(ls "$OUT"/*.log.gz 2>/dev/null | wc -l | tr -d ' ')
echo "manifest lines   : $MANIFEST_LINES (expected $GAMES)"
echo "teams.json files : $TEAMS_FILES (expected $GAMES)"
echo "raw log files    : $LOG_FILES (expected $((GAMES*2)))"
echo "out dir size     : $(du -sh "$OUT" | cut -f1)"
if [ "$MANIFEST_LINES" -eq "$GAMES" ] && [ "$TEAMS_FILES" -eq "$GAMES" ]; then
  echo "ACCEPTANCE: PASS"
else
  echo "ACCEPTANCE: FAIL"
  FARM_RC=1
fi
exit $FARM_RC
