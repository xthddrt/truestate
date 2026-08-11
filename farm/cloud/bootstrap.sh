#!/bin/bash
# True-state teacher farm -- box boot.
#
# Prepended by the launcher (launch_canary.sh / launch_fleet.sh):
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_DEFAULT_REGION
#   S3_BUCKET, S3_CODE (prefix holding code.tar.gz), S3_PREFIX (this box's prefix)
#   MODE            farm | canary
#   LANES           farm mode: lanes on this box
#   LANES_PER_SERVER  lanes per node PS process (4-6; node is single threaded and
#                     one process' websocket loop saturates before the box does)
#   GAMES_TARGET    farm mode: finished games before self-terminate (0 = until DRAIN)
#   RUNGS           canary mode: space-separated lane counts, e.g. "8 16 24 32"
#   RUNG_SECONDS    canary mode: wall seconds per rung (900)
#   WARM_SECONDS    canary mode: warm-up excluded from the measured window (300)
#
# Runs on the BAKED ladder AMI (ami-0287b59d88f3fe375): /opt/venv already carries
# foul-play's python deps and the poke-engine wheel, which is the expensive part.
# node is NOT on that image, so it is installed here.
#
# WHY npm ci INSTEAD OF SHIPPING node_modules: pokemon-showdown builds itself with
# esbuild, whose binary ships as a per-platform optional dep (@esbuild/darwin-arm64
# on the Mac). A macOS node_modules cannot transpile on linux/x86_64, so the
# tarball omits node_modules AND dist (they would have to be rebuilt anyway) and
# the box runs `npm ci` + one `node build` -- ~2 min, once per box.
set -uo pipefail
exec > /root/run.log 2>&1

DONE_OK=0
finish() {
  rc=$?
  trap - ERR EXIT
  if [ "$DONE_OK" = "1" ]; then exit 0; fi
  echo "FAILED rc=$rc"
  cat /root/run.log > /dev/console 2>/dev/null || true
  aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/FAILED.log" || true
  shutdown -h now
}
trap finish ERR EXIT
set -eE
export HOME=/root

MODE="${MODE:-farm}"
LANES="${LANES:-8}"
LANES_PER_SERVER="${LANES_PER_SERVER:-6}"
GAMES_TARGET="${GAMES_TARGET:-0}"
RUNGS="${RUNGS:-8 16 24 32}"
RUNG_SECONDS="${RUNG_SECONDS:-900}"
WARM_SECONDS="${WARM_SECONDS:-300}"
BASE_PORT="${BASE_PORT:-8001}"
NODE_VER="${NODE_VER:-v22.14.0}"
OUT=/opt/farm-out
LOGS=/opt/farm-logs
mkdir -p "$OUT" "$LOGS"

TOKEN=$(curl -s -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 600" \
  http://169.254.169.254/latest/api/token || true)
imds() { curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
  "http://169.254.169.254/latest/meta-data/$1" || true; }
INSTANCE_ID=$(imds instance-id)
INSTANCE_TYPE=$(imds instance-type)
NPROC=$(nproc)
echo "box $INSTANCE_ID $INSTANCE_TYPE ${NPROC}vCPU mode=$MODE"

# ---------------------------------------------------------------- node 22
# PS's own build script hard-refuses anything older than node 22.
cd /opt
curl -fsSL -o node.tar.xz \
  "https://nodejs.org/dist/$NODE_VER/node-$NODE_VER-linux-x64.tar.xz"
tar xf node.tar.xz && rm -f node.tar.xz
rm -rf /opt/node && mv "node-$NODE_VER-linux-x64" /opt/node
export PATH=/opt/node/bin:$PATH
node --version

# ---------------------------------------------------------------- code
aws s3 cp "s3://$S3_BUCKET/$S3_CODE/code.tar.gz" /opt/code.tar.gz
tar xzf /opt/code.tar.gz -C /opt

# ---------------------------------------------------------------- PS deps+build
cd /opt/pokemon-showdown
[ -f config/config.js ] || cp config/config-example.js config/config.js
# repl sockets are per-process unix sockets under ./logs/repl and K servers share
# one checkout; chat logging is dead weight for a headless farm.
printf '\nexports.repl = false;\nexports.logchat = false;\n' >> config/config.js
npm ci --no-audit --no-fund --silent
node build   # ONCE. Servers then start with --skip-build: `start` otherwise runs
             # `node build` unconditionally and K concurrent builds race on dist/.

# ---------------------------------------------------------------- python deps
grep -v poke-engine /opt/foul-play/requirements.txt > /tmp/req.txt
/opt/venv/bin/pip install -q -r /tmp/req.txt

# lane.py reads all three of these from the environment
export FARM_FP_DIR=/opt/foul-play
export FARM_FP_PYTHON=/opt/venv/bin/python
export FARM_NN_WEIGHTS=/opt/valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin

# fail loud: a farm that silently drops --emit-infostate-rows produces nothing of
# value, and lane.py's graceful degradation would hide exactly that.
cd /opt/foul-play
/opt/venv/bin/python run.py --help 2>&1 | grep -q -- "--emit-infostate-rows" \
  || { echo "foul-play has no --emit-infostate-rows -- refusing to farm"; exit 1; }
PE_NN_WEIGHTS="$FARM_NN_WEIGHTS" /opt/venv/bin/python -c \
  "from poke_engine import engine_config; c=engine_config(); print(c); assert 'nn_active=true' in c"

# ---------------------------------------------------------------- rung stats
cat > /opt/rung_stat.py <<'PYEOF'
"""Fold one canary rung's output into canary_result.json (cumulative)."""
import glob, json, os, statistics, sys

root, lanes, servers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
n_warm, t_warm, n_end, t_end = (float(x) for x in sys.argv[4:8])
box = {"instance_type": sys.argv[8], "vcpu": int(sys.argv[9]),
       "lanes_per_server": int(sys.argv[10])}
res_path, rung_path = sys.argv[11], sys.argv[12]


def _jsonl(pat):
    out = []
    for p in glob.glob(pat):
        with open(p, errors="replace") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


recs = _jsonl(os.path.join(root, "g*", "manifest.jsonl"))
fails = _jsonl(os.path.join(root, "g*", "failures.jsonl"))
rows_bytes = rows_files = 0
for g in glob.glob(os.path.join(root, "g*", "rows")):
    for dirpath, _dirs, files in os.walk(g):
        for fn in files:
            rows_files += 1
            try:
                rows_bytes += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass

window = max(1e-9, t_end - t_warm)
measured = n_end - n_warm
errs = {}
for f in fails:
    key = str(f.get("error", "?")).split(":")[0].split(" ")[0]
    errs[key] = errs.get(key, 0) + 1
durs = [r["duration_s"] for r in recs if r.get("duration_s") is not None]
boots = [r.get("boot_s", 0) for r in recs]

# steady-state window only: games in flight at t_warm and at t_end cancel, so the
# rate is unbiased by boot ramp or by the kill that ends the rung.
rung = {
    "lanes": lanes,
    "servers": servers,
    "window_s": round(window, 1),
    "games_in_window": int(measured),
    "games_total_rung": len(recs),
    "games_per_hour_box": round(measured / window * 3600.0, 1),
    "games_per_hour_lane": round(measured / window * 3600.0 / lanes, 2),
    "games_failed": len(fails),
    "failure_rate": round(len(fails) / max(1, len(fails) + len(recs)), 4),
    "failure_kinds": errs,
    "mean_duration_s": round(statistics.mean(durs), 1) if durs else None,
    "median_duration_s": round(statistics.median(durs), 1) if durs else None,
    "mean_boot_s": round(statistics.mean(boots), 1) if boots else None,
    "loadavg_1m": round(os.getloadavg()[0], 2),
    "rows_files": rows_files,
    "rows_mb_per_game": (round(rows_bytes / 1e6 / len(recs), 3) if recs else None),
}
with open(rung_path, "a") as f:
    f.write(json.dumps(rung) + "\n")
rungs = []
with open(rung_path, errors="replace") as f:
    for line in f:
        try:
            rungs.append(json.loads(line))
        except Exception:
            pass
best = max(rungs, key=lambda r: r["games_per_hour_box"]) if rungs else None
with open(res_path, "w") as f:
    json.dump({"box": box, "rungs": rungs,
               "best_rung_lanes": best["lanes"] if best else None,
               "best_games_per_hour_box":
                   best["games_per_hour_box"] if best else None}, f, indent=1)
print(json.dumps(rung))
PYEOF

# ---------------------------------------------------------------- server/farm
PS_PIDS=()
start_servers() {  # $1 = server count
  local k="$1" i port t
  cd /opt/pokemon-showdown
  PS_PIDS=()
  for i in $(seq 0 $((k - 1))); do
    port=$((BASE_PORT + i))
    : > "$LOGS/ps_$port.log"
    nohup node ./pokemon-showdown start --skip-build --no-security "$port" \
      > "$LOGS/ps_$port.log" 2>&1 &
    PS_PIDS+=($!)
  done
  for i in $(seq 0 $((k - 1))); do
    port=$((BASE_PORT + i))
    for t in $(seq 1 180); do
      grep -q "now listening on" "$LOGS/ps_$port.log" && break
      [ "$t" -lt 180 ] || {
        echo "server :$port never listened"; tail -40 "$LOGS/ps_$port.log"; return 1; }
      sleep 1
    done
  done
  echo "$k PS server(s) up on ports $BASE_PORT..$((BASE_PORT + k - 1))"
}

stop_servers() {
  pkill -f "/opt/pokemon-showdown" 2>/dev/null || true
  sleep 3
  pkill -9 -f "/opt/pokemon-showdown" 2>/dev/null || true
  PS_PIDS=()
}

FARM_PIDS=()
start_farm() {  # $1=total lanes  $2=servers  $3=out root  $4=games per group
  local lanes="$1" k="$2" root="$3" games="$4" i base extra n port
  FARM_PIDS=()
  base=$((lanes / k)); extra=$((lanes % k))
  for i in $(seq 0 $((k - 1))); do
    n=$base
    [ "$i" -lt "$extra" ] && n=$((n + 1))
    [ "$n" -gt 0 ] || continue
    port=$((BASE_PORT + i))
    mkdir -p "$root/g$i/rows"
    nohup /opt/venv/bin/python /opt/truestate/farm/run_farm.py \
      --out "$root/g$i" --lanes "$n" --games "$games" --port "$port" \
      --emit-rows-dir "$root/g$i/rows" \
      > "$LOGS/farm_g$i.log" 2>&1 &
    FARM_PIDS+=($!)
    echo "farm group $i: $n lanes -> :$port"
  done
}

stop_farm() {
  pkill -f "truestate/farm/run_farm.py" 2>/dev/null || true
  pkill -f "run.py --websocket-uri" 2>/dev/null || true
  sleep 5
  pkill -9 -f "truestate/farm/run_farm.py" 2>/dev/null || true
  pkill -9 -f "run.py --websocket-uri" 2>/dev/null || true
  FARM_PIDS=()
}

games_done() { cat "$1"/g*/manifest.jsonl 2>/dev/null | wc -l | tr -d ' '; }

# ---------------------------------------------------------------- sync + drain
# In canary MODE the payload is deliberately NOT synced: `aws s3 sync` walking
# tens of thousands of row files every 60 s would steal exactly the CPU and page
# cache the saturation measurement is trying to characterise.
sync_out() {
  if [ "$MODE" = "farm" ]; then
    aws s3 sync "$OUT" "s3://$S3_BUCKET/$S3_PREFIX/" --quiet \
      --exclude "*/.work/*" --exclude "*.work*" || true
  fi
  aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/run.log" --quiet || true
}
( while true; do sleep 60; sync_out; done ) &

# spot-reclaim watcher: same contract as the ladder fleet -- write DRAIN, then
# sync hard until the box dies.
( while true; do
    TK=$(curl -s -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" \
      http://169.254.169.254/latest/api/token || true)
    ACT=$(curl -s -H "X-aws-ec2-metadata-token: $TK" \
      http://169.254.169.254/latest/meta-data/spot/instance-action || true)
    if echo "$ACT" | grep -q '"action"'; then
      date -u +%FT%TZ > /opt/DRAIN
      echo "$ACT" > "$OUT/reclaim_notice.json"
      while true; do sync_out; sleep 10; done
    fi
    sleep 5
  done ) &

touch /opt/READY && aws s3 cp /opt/READY "s3://$S3_BUCKET/$S3_PREFIX/READY"

# ---------------------------------------------------------------- run
if [ "$MODE" = "canary" ]; then
  RES=/opt/canary_result.json
  RUNGJL=/opt/canary_rungs.jsonl
  : > "$RUNGJL"
  for L in $RUNGS; do
    K=$(( (L + LANES_PER_SERVER - 1) / LANES_PER_SERVER ))
    ROOT="$OUT/rung_$L"
    rm -rf "$ROOT"; mkdir -p "$ROOT"
    echo "=== rung: $L lanes / $K servers ($(date -u +%FT%TZ))"
    start_servers "$K"
    start_farm "$L" "$K" "$ROOT" 1000000
    sleep "$WARM_SECONDS"
    N_WARM=$(games_done "$ROOT"); T_WARM=$(date +%s)
    sleep $((RUNG_SECONDS - WARM_SECONDS))
    N_END=$(games_done "$ROOT"); T_END=$(date +%s)
    stop_farm
    stop_servers
    /opt/venv/bin/python /opt/rung_stat.py "$ROOT" "$L" "$K" \
      "$N_WARM" "$T_WARM" "$N_END" "$T_END" \
      "$INSTANCE_TYPE" "$NPROC" "$LANES_PER_SERVER" "$RES" "$RUNGJL"
    # publish after EVERY rung: a box that dies at rung 4 still leaves 3 real ones
    aws s3 cp "$RES" "s3://$S3_BUCKET/$S3_PREFIX/canary_result.json"
    aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/run.log" || true
    if [ -f /opt/DRAIN ]; then echo "DRAIN during canary -- stopping ramp"; break; fi
  done
  # rows/teams are not the canary's product; keep the upload small
  aws s3 cp "$RES" "s3://$S3_BUCKET/$S3_PREFIX/canary_result.json"
  aws s3 cp "$RUNGJL" "s3://$S3_BUCKET/$S3_PREFIX/canary_rungs.jsonl"
  for f in "$LOGS"/farm_g*.log "$LOGS"/ps_*.log; do
    [ -f "$f" ] && aws s3 cp "$f" "s3://$S3_BUCKET/$S3_PREFIX/logs/$(basename "$f")" || true
  done
  touch /opt/CANARY_DONE
  aws s3 cp /opt/CANARY_DONE "s3://$S3_BUCKET/$S3_PREFIX/CANARY_DONE"
else
  K=$(( (LANES + LANES_PER_SERVER - 1) / LANES_PER_SERVER ))
  ROOT="$OUT/farm"
  mkdir -p "$ROOT"
  PER_GROUP=1000000
  [ "$GAMES_TARGET" -gt 0 ] && PER_GROUP=$(( (GAMES_TARGET + K - 1) / K ))
  start_servers "$K"
  start_farm "$LANES" "$K" "$ROOT" "$PER_GROUP"
  # DRAIN (spot notice or a manual /opt/DRAIN) stops the lanes; run_farm.py itself
  # only knows a game target, so the kill is the drain mechanism.
  ( while true; do
      if [ -f /opt/DRAIN ]; then stop_farm; break; fi
      sleep 10
    done ) &
  for p in "${FARM_PIDS[@]}"; do wait "$p" || true; done
  stop_farm
  stop_servers
  echo "farm finished: $(games_done "$ROOT") games"
fi

sync_out
touch /opt/DRAINED && aws s3 cp /opt/DRAINED "s3://$S3_BUCKET/$S3_PREFIX/DRAINED"
aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/run.log" || true
DONE_OK=1
shutdown -h now
