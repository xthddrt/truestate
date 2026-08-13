#!/bin/bash
# rl1 box boot -- net-vs-net generation.
#
# Prepended by the launcher:
#   AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_DEFAULT_REGION
#   S3_BUCKET, S3_CODE, S3_PREFIX   (S3_PREFIX is incarnation-unique: <box>-<ts>)
#   MODE            c4a | gen
#   RUNGS           c4a: lane counts, e.g. "96 128 160 192"
#   RUNG_SECONDS    c4a: wall seconds per rung   WARM_SECONDS: excluded warm-up
#   LANES           gen: lanes on this box       GAMES_TARGET: games to produce
#   LANES_PER_SERVER, BASE_PORT
#
# What is different from farm1's bootstrap.sh, and why:
#   * TORCH. farm1 boxes ran the search bot and never needed it; every rl1 game
#     is two nets, so /opt/venv gets the CPU torch wheel. This is the one new
#     hard dependency and it is verified before any game runs.
#   * TRUESTATE_DIR=/opt/truestate. fp/truestate_policy.py defaults that to
#     Sally's Mac path; unset, EVERY net decision raises and silently falls back
#     to the search bot -- the games would look fine and be worthless.
#   * S3 sync is ON during measurement (farm1's canary carve-out is deleted:
#     it made the canary measure a machine that does not exist).
#   * PS servers are RESTARTED between rungs/iterations. A SIGKILLed lane
#     poisons its username on a long-lived server -- the next login rejoins the
#     stale battle and forfeits on inactivity, and that lane never recovers
#     (C3: 1 ok / 6 timeouts poisoned vs 60/60 after restart).
#   * heartbeat.jsonl every 30s so throughput is observable live instead of
#     being reconstructed from S3 LastModified afterwards.
set -uo pipefail
exec > /root/run.log 2>&1

DONE_OK=0
MAIN_PID=""
finish() {
  rc=$?
  trap - ERR EXIT            # disarm FIRST: a failure inside finish must not recurse
  # ONLY the main shell may run this. bash runs an inherited EXIT trap in EVERY
  # forked subshell -- including the ones `$( )` creates -- so without this guard
  # a heartbeat line like printf "$(games_done ...)" runs finish inside the
  # substitution and calls `shutdown -h now`. That is exactly how the first C4a
  # box killed itself 6 s into rung 96, with finish's own output captured into
  # heartbeat.jsonl mid-JSON. Guard on BASHPID, not $$: $$ stays the parent's.
  if [ -n "$MAIN_PID" ] && [ "$BASHPID" != "$MAIN_PID" ]; then exit 0; fi
  if [ "$DONE_OK" = "1" ]; then exit 0; fi
  echo "FAILED rc=$rc"
  cat /root/run.log > /dev/console 2>/dev/null || true
  aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/FAILED.log" || true
  # the server/farm logs are where a start failure actually explains itself;
  # they used to upload only at the END of a successful ramp, so the one run
  # that needed them shipped nothing.
  tar czf /opt/failed_logs.tar.gz -C /opt farm-logs 2>/dev/null || true
  aws s3 cp /opt/failed_logs.tar.gz "s3://$S3_BUCKET/$S3_PREFIX/FAILED_logs.tar.gz" || true
  echo "{\"rc\":$rc,\"t\":\"$(date -u +%FT%TZ)\"}" > /opt/FAILED
  aws s3 cp /opt/FAILED "s3://$S3_BUCKET/$S3_PREFIX/FAILED" || true
  shutdown -h now
}
trap finish ERR EXIT
set -eE
MAIN_PID="$BASHPID"
export HOME=/root

MODE="${MODE:-c4a}"
# Density is a RATIO, not a constant (Sally 2026-08-11, from C4a): 4 lanes per
# vCPU, ~6 lanes per PS server. Measured on m7a.4xlarge/16 vCPU: 64 lanes =
# 3,452 games/hr at p95 78.5 s, 96 lanes = 3,500/hr (+1.4%, inside Poisson
# noise) at p95 119.8 s, 128 lanes = TOTAL COLLAPSE (0 games, 100% failures).
# Expressed as a ratio, any fallback instance type the capacity ladder lands on
# stays on the plateau automatically instead of inheriting a stale 64.
LANES_PER_VCPU="${LANES_PER_VCPU:-4}"
LANES="${LANES:-}"
LANES_PER_SERVER="${LANES_PER_SERVER:-6}"
S3_RUN="${S3_RUN:-truestate/rl1/c4b}"
export S3_RUN
ITER_START="${ITER_START:-0}"; ITER_END="${ITER_END:-0}"
PAIR_GATE_BLOCKING="${PAIR_GATE_BLOCKING:-1}"
ITER="${ITER:-0}"
N_BOXES="${N_BOXES:-4}"
GAMES_TARGET="${GAMES_TARGET:-0}"
RUNGS="${RUNGS:-96 128 160 192}"
RUNG_SECONDS="${RUNG_SECONDS:-1200}"
WARM_SECONDS="${WARM_SECONDS:-300}"
BASE_PORT="${BASE_PORT:-8001}"
NODE_VER="${NODE_VER:-v22.14.0}"
TEMP="${FARM_TS_TEMP:-1.0}"
# TEACHER=1 -- the v7 teacher-data campaign. BOTH sides are the v6 SEARCH bot
# (valuenet_v6ref_nopuct.bin via poke-engine), not a truestate net, so this box
# needs no torch, no checkpoint and no net preflight. The only teacher knobs are
# search time and world count; lane.py reads both from the environment, which is
# why they are exported rather than baked into a second copy of TEACHER_ARGS.
TEACHER="${TEACHER:-0}"
export FARM_SEARCH_MS="${FARM_SEARCH_MS:-50}"
export FARM_WORLDS="${FARM_WORLDS:-2}"
# 300, not run_farm.py's 180: that default was sized for net-only RL games with
# no search in the loop. A 100ms/decision teacher game is ~2x farm1's 50ms games
# (farm1 p90 = 45.8s), and the ceiling must sit far above the real p99 or it
# starts truncating healthy long games and calling them failures.
TIMEOUT_S="${TIMEOUT_S:-180}"
# Games per batch. Batches exist to bound three things at once: PS servers are
# restarted between them (a SIGKILLed lane poisons its username on a live
# server), the team-pair audit runs per batch, and synced-then-pruned batches
# keep the 60s `s3 sync` cycle O(one batch) instead of O(whole box) -- farm1's
# sync degraded 74s -> 134s within an hour at ~36k objects/box.
BATCH_GAMES="${BATCH_GAMES:-1500}"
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
[ -n "$LANES" ] || LANES=$((NPROC * LANES_PER_VCPU))
BOX_TAG="${BOX_TAG:-$INSTANCE_ID}"
# Incarnation-unique prefix, decided ON THE BOX (postmortem fix 3). farm1 set
# S3_PREFIX=box-$n from the launcher with no incarnation component, so every
# spot relaunch synced a fresh short manifest.jsonl over its predecessor's and
# orphaned ~199,925 completed games -- 44% of the corpus, unindexed.
# Deriving it from $INSTANCE_ID here makes collisions impossible by construction
# rather than by launcher discipline, which is also what lets a whole region
# launch as ONE `run-instances --count N` sharing a single user-data blob.
if [ "${PREFIX_PER_INSTANCE:-0}" = "1" ]; then
  S3_PREFIX="$S3_PREFIX/$INSTANCE_ID"
  BOX_TAG="$BOX_TAG-$INSTANCE_ID"
fi
echo "box $INSTANCE_ID $INSTANCE_TYPE ${NPROC}vCPU mode=$MODE lanes=$LANES prefix=$S3_PREFIX"

# refuse to start over a foreign incarnation's READY (farm1 lost 44% of its
# corpus to a relaunch clobbering the previous incarnation's prefix)
if aws s3 ls "s3://$S3_BUCKET/$S3_PREFIX/READY" >/dev/null 2>&1; then
  echo "REFUSING: $S3_PREFIX/READY already exists (foreign incarnation)"; exit 1
fi

# ---------------------------------------------------------------- node 22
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
printf '\nexports.repl = false;\nexports.logchat = false;\n' >> config/config.js
npm ci --no-audit --no-fund --silent
node build   # ONCE; servers then use --skip-build or K builds race on dist/

# ---------------------------------------------------------------- python deps
grep -v poke-engine /opt/foul-play/requirements.txt > /tmp/req.txt
/opt/venv/bin/pip install -q -r /tmp/req.txt

# BUILD_ENGINE=1 -- rebuild poke-engine from the SHIPPED source instead of using
# the AMI's baked wheel. Required whenever the run's purpose is to validate a
# particular engine tree (a merge-train validation run); harmless to leave off
# for ordinary generation, which is why it is gated rather than default.
#
# Two traps, both paid for already:
#   * --force-reinstall --no-deps: the built wheel and the baked one share a
#     version string, so a plain `pip install` says "Requirement already
#     satisfied" and leaves the OLD engine active (v7 canary 7).
#   * gcc: the AMI ships rustup but no C toolchain, so every Rust build script
#     fails with `linker cc not found` (v7 canary 6).
if [ "${BUILD_ENGINE:-0}" = "1" ]; then
  echo "=== building poke-engine from shipped source (ENGINE_SHA=${ENGINE_SHA:-unset})"
  dnf install -y -q gcc gcc-c++ make >/dev/null
  cc --version | head -1
  command -v cargo >/dev/null 2>&1 || \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
  cargo --version
  time /opt/venv/bin/pip install -q --force-reinstall --no-deps /opt/poke-engine/poke-engine-py \
    --config-settings="build-args=--features poke-engine/terastallization --no-default-features"
  /opt/venv/bin/python -c "import poke_engine; print('poke_engine rebuilt OK')"
  # Tie the artifacts to the tree they were generated with, in the run prefix
  # itself -- a validation run whose engine provenance is unrecorded proves
  # nothing later.
  printf '{"engine_sha":"%s","box":"%s","t":"%s"}\n' \
    "${ENGINE_SHA:-unset}" "$INSTANCE_ID" "$(date -u +%FT%TZ)" > /opt/ENGINE_SHA.json
  aws s3 cp /opt/ENGINE_SHA.json "s3://$S3_BUCKET/$S3_PREFIX/ENGINE_SHA.json" || true
fi
# CPU torch: the GPU wheel is ~2.5 GB of CUDA the box will never use.
# TEACHER boxes never load a net at all, so they skip it entirely -- one less
# ~200 MB download and one less external dependency that can fail at boot.
if [ "$TEACHER" != "1" ]; then
/opt/venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch
/opt/venv/bin/python -c "import torch; print('torch', torch.__version__)"
fi

export FARM_FP_DIR=/opt/foul-play
export FARM_FP_PYTHON=/opt/venv/bin/python
export FARM_NN_WEIGHTS=/opt/valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin
export TRUESTATE_DIR=/opt/truestate          # load-bearing, see header
export FP_LOCAL_LOGIN=1                      # never touch the public login service
export PYTHONPATH=/opt/truestate

# Empty on TEACHER boxes: start_farm passes it as FARM_TRUESTATE_NET, and
# lane.py's side_nets() treats "" as falsy -> no --truestate-net -> both sides
# are the v6 search bot. That is the ONE switch that makes these teacher games
# rather than net-vs-net games, so it is asserted in the preflight below.
if [ "$TEACHER" = "1" ]; then NET=""; else NET="${NET:-/opt/truestate/ts_g500k.pt}"; fi

# ---------------------------------------------------------------- fail loud
cd /opt/foul-play
/opt/venv/bin/python run.py --help > /tmp/fp_help.txt 2>&1 || true
grep -q -- "--emit-infostate-rows" /tmp/fp_help.txt \
  || { echo "foul-play lacks --emit-infostate-rows -- refusing"; exit 1; }
if [ "$TEACHER" != "1" ]; then
grep -q -- "--truestate-temperature" /tmp/fp_help.txt \
  || { echo "foul-play lacks --truestate-temperature -- refusing"; exit 1; }
fi
# the net must actually LOAD here, not at the first decision of the first game:
# a broken checkpoint or vocab would otherwise degrade every lane to the search
# bot and produce a corpus that looks healthy and teaches the wrong policy.
if [ "$TEACHER" = "1" ]; then
  # The teacher's weights are the poke-engine .bin the SEARCH bot loads, not a
  # torch checkpoint. Assert it is present and non-empty; a missing file would
  # otherwise surface as every lane failing mid-game.
  [ -s /opt/valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin ] \
    || { echo "teacher net .bin missing -- refusing"; exit 1; }
  # The sidecar carries the net's OWN search constants (tau/sigma/UCB). Without
  # it foul-play silently falls back to the CHAMPION's constants -- config.py
  # says so in as many words -- which does not crash, does not warn in any way
  # a fleet would notice, and just makes every search subtly wrong. Neither
  # packer shipped it before this run; it is asserted here AND re-asserted from
  # the preflight game's own log, because a present file is not proof it applied.
  [ -s /opt/valuenet/m4_artifacts/valuenet_v6ref_nopuct.constants.json ] \
    || { echo "teacher .constants.json sidecar missing -- refusing"; exit 1; }
  echo "teacher net ok: $(stat -c%s /opt/valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin) bytes + constants sidecar"
else
TRUESTATE_DIR=/opt/truestate /opt/venv/bin/python - <<PYEOF
import sys
sys.path.insert(0, "/opt/truestate")
import torch
from model import TrueStateNet
blob = torch.load("$NET", map_location="cpu", weights_only=False)
net = TrueStateNet(); net.load_state_dict(blob.get("model", blob)); net.eval()
print("net loaded ok:", sum(p.numel() for p in net.parameters()), "params")
PYEOF
fi

# ---------------------------------------------------------------- rung stats
cat > /opt/rung_stat.py <<'PYEOF'
"""Fold one rung's MEASURED WINDOW into c4a_result.json (cumulative).

Only games that finished after the warm-up are counted. `.warm_counts` holds
each group's manifest line count at T_WARM, so the window is exact per group --
taking all of a rung's games would let the boot ramp depress every number, which
is precisely the projection error that oversized farm1 by 2.5-3.3x.
"""
import glob, json, os, statistics, sys

root, lanes, servers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t_warm, t_end = float(sys.argv[4]), float(sys.argv[5])
box = {"instance_type": sys.argv[6], "vcpu": int(sys.argv[7]),
       "lanes_per_server": int(sys.argv[8])}
rss_kb, loadavg = float(sys.argv[9]), float(sys.argv[10])
res_path, rung_path = sys.argv[11], sys.argv[12]
# argv[13]: publish an in-progress snapshot of the CURRENT rung instead of
# folding a finished one in. A spot reclaim mid-rung then costs <=60 s of
# measurement rather than the whole 20-minute rung (two boxes lost that way).
partial_path = sys.argv[13] if len(sys.argv) > 13 else ""

warm = {}
wc = os.path.join(root, ".warm_counts")
if os.path.exists(wc):
    for line in open(wc):
        g, n = line.split()
        warm[g] = int(n)

recs, fails = [], []
for p in sorted(glob.glob(os.path.join(root, "g*", "manifest.jsonl"))):
    g = os.path.basename(os.path.dirname(p))
    skip = warm.get(g, 0)
    for i, line in enumerate(open(p, errors="replace")):
        if i < skip:
            continue
        try:
            recs.append(json.loads(line))
        except Exception:
            pass
for p in glob.glob(os.path.join(root, "g*", "failures.jsonl")):
    for line in open(p, errors="replace"):
        try:
            fails.append(json.loads(line))
        except Exception:
            pass

window = max(1e-9, t_end - t_warm)
durs = sorted(r["duration_s"] for r in recs if r.get("duration_s") is not None)
boots = [r.get("boot_s", 0) for r in recs]
errs = {}
for f in fails:
    k = str(f.get("error", "?")).split(":")[0].split(" ")[0]
    errs[k] = errs.get(k, 0) + 1


def pct(xs, q):
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1) if xs else None


mean_dur = statistics.mean(durs) if durs else 0.0
mean_boot = statistics.mean(boots) if boots else 0.0
rung = {
    "lanes": lanes, "servers": servers, "window_s": round(window, 1),
    "games_in_window": len(recs),
    "games_per_hour_box": round(len(recs) / window * 3600.0, 1),
    "games_per_hour_lane": round(len(recs) / window * 3600.0 / lanes, 2),
    "games_failed": len(fails), "failure_kinds": errs,
    "failure_rate": round(len(fails) / max(1, len(fails) + len(recs)), 4),
    "mean_duration_s": round(mean_dur, 1),
    "median_duration_s": pct(durs, 0.50), "p95_duration_s": pct(durs, 0.95),
    "mean_boot_s": round(mean_boot, 1),
    "boot_fraction": round(mean_boot / mean_dur, 3) if mean_dur else None,
    "rss_mb_per_lane": round(rss_kb / 1024.0 / lanes, 1),
    "rss_gb_total": round(rss_kb / 1024.0 / 1024.0, 2),
    "loadavg_1m": loadavg, "load_per_vcpu": round(loadavg / box["vcpu"], 2),
}
if partial_path:
    rung["partial"] = True
    rung["box"] = box
    json.dump(rung, open(partial_path, "w"), indent=1)
    print(json.dumps(rung))
    sys.exit(0)
with open(rung_path, "a") as f:
    f.write(json.dumps(rung) + "\n")
rungs = [json.loads(l) for l in open(rung_path, errors="replace") if l.strip()]
clean = [r for r in rungs if r["games_failed"] == 0] or rungs
best = max(clean, key=lambda r: r["games_per_hour_box"])
json.dump({"box": box, "rungs": rungs, "best_rung_lanes": best["lanes"],
           "best_games_per_hour_box": best["games_per_hour_box"]},
          open(res_path, "w"), indent=1)
print(json.dumps(rung))
PYEOF

# ---------------------------------------------------------------- server/farm
start_servers() {
  local k="$1" i port t
  cd /opt/pokemon-showdown
  for i in $(seq 0 $((k - 1))); do
    port=$((BASE_PORT + i))
    : > "$LOGS/ps_$port.log"
    nohup node ./pokemon-showdown start --skip-build --no-security "$port" \
      > "$LOGS/ps_$port.log" 2>&1 &
  done
  for i in $(seq 0 $((k - 1))); do
    port=$((BASE_PORT + i))
    for t in $(seq 1 240); do
      grep -q "now listening on" "$LOGS/ps_$port.log" && break
      [ "$t" -lt 240 ] || {
        echo "server :$port never listened; last 40 lines:"
        tail -40 "$LOGS/ps_$port.log" || true
        return 1; }
      sleep 1
    done
  done
  echo "$k PS server(s) up on $BASE_PORT..$((BASE_PORT + k - 1))"
}

stop_servers() {
  pkill -f "/opt/pokemon-showdown" 2>/dev/null || true
  sleep 3
  pkill -9 -f "/opt/pokemon-showdown" 2>/dev/null || true
}

FARM_PIDS=()
start_farm() {  # $1=lanes $2=servers $3=root $4=games/group $5=netA $6=netB $7=side
  local lanes="$1" k="$2" root="$3" games="$4" na="$5" nb="$6" sd="${7:-a}"
  local i base extra n port
  FARM_PIDS=()
  base=$((lanes / k)); extra=$((lanes % k))
  for i in $(seq 0 $((k - 1))); do
    n=$base
    [ "$i" -lt "$extra" ] && n=$((n + 1))
    [ "$n" -gt 0 ] || continue
    port=$((BASE_PORT + i))
    mkdir -p "$root/g$i/rows"
    # net-vs-net: BOTH sides are nets. No --log-level (DEBUG default = the
    # protocol frames the Track-1 conformance sweep needs). --timeout-s comes
    # from run_farm's 180s default, sized for net-only games.
    FARM_TRUESTATE_NET="$na" FARM_TS_NET_B="$nb" FARM_NET_SIDE="$sd" \
    FARM_TS_TEMP="$TEMP" FP_LOCAL_LOGIN=1 \
    nohup /opt/venv/bin/python /opt/truestate/farm/run_farm.py \
      --out "$root/g$i" --lanes "$n" --games "$games" --port "$port" \
      --timeout-s "$TIMEOUT_S" \
      --emit-rows-dir "$root/g$i/rows" \
      > "$LOGS/farm_g$i.log" 2>&1 &
    FARM_PIDS+=($!)
  done
  echo "farm: $lanes lanes over $k groups (side $sd)"
}

wait_farm() { local p; for p in "${FARM_PIDS[@]:-}"; do wait "$p" 2>/dev/null || true; done; }

stop_farm() {
  pkill -f "truestate/farm/run_farm.py" 2>/dev/null || true
  pkill -f "run.py --websocket-uri" 2>/dev/null || true
  sleep 5
  pkill -9 -f "truestate/farm/run_farm.py" 2>/dev/null || true
  pkill -9 -f "run.py --websocket-uri" 2>/dev/null || true
}

# `find`, not a fixed-depth glob: c4a writes rung_<N>/g<k>/manifest.jsonl but
# gen writes iter/<batch>/g<k>/manifest.jsonl, and the fixed g*/ glob counted
# ZERO for every gen box. That is what made four busy boxes look idle for 50
# minutes while they were in fact playing games (C4b, 2026-08-11).
games_done() { find "$1" -name manifest.jsonl -exec cat {} + 2>/dev/null | wc -l | tr -d ' '; }
fails_done() { find "$1" -name failures.jsonl -exec cat {} + 2>/dev/null | wc -l | tr -d ' '; }
lane_rss_kb() { ps -eo rss,args 2>/dev/null \
  | awk '/run\.py --websocket-uri/ {s+=$1} END {printf "%d", s+0}'; }

# ---------------------------------------------------------------- team pairs
# NO (p1,p2) TEAM PAIR MAY EVER REPEAT across the whole corpus (Sally). The
# servers generate teams fresh per battle from OS-entropy-seeded PRNGs, so at
# randbats' team-space size a collision is a PRNG seeding defect BY DEFINITION,
# never chance -- and this box restarts its PS servers once per batch, i.e. it
# reseeds constantly, which is precisely the condition that could produce one.
# Hash formula is byte-identical to harvest.team_pair_audit so the hashes from
# this fleet are directly comparable with every other corpus we have.
# Scope note: this catches WITHIN-BOX repeats. Cross-box repeats are caught by
# the supervisor, which accumulates every box's uploaded hashes run-wide -- a
# box cannot see another box's teams, so that half cannot be done here.
pair_audit() {   # $1=batch root  $2=batch label
  local root="$1" lbl="$2" f="/opt/pairs_$2.txt" n dup
  /opt/venv/bin/python - "$root" "$f" <<'PYEOF'
import glob, hashlib, json, os, sys
root, out = sys.argv[1], sys.argv[2]

def species(t):
    # mirrors harvest._species_list: the sidecar's per-side value is
    # {"user":..,"team":[{"species":..},..]}, and only species take part
    if isinstance(t, dict):
        t = t.get("team") or t.get("pokemon") or []
    return sorted([m.get("species", "") for m in (t or [])
                   if isinstance(m, dict) and m.get("species")])

n = 0
with open(out, "w") as fh:
    for p in sorted(glob.glob(os.path.join(root, "**", "*.teams.json"),
                              recursive=True)):
        try:
            b = json.load(open(p))
        except Exception:
            continue
        gid = os.path.basename(p)[: -len(".teams.json")]
        h = hashlib.sha1(json.dumps(
            [species(b.get("p1")), species(b.get("p2"))],
            sort_keys=True).encode()).hexdigest()
        fh.write("%s\t%s\n" % (h, gid))
        n += 1
print(n)
PYEOF
  n=$(wc -l < "$f" | tr -d ' ')
  cat "$f" >> /opt/pair_hashes_box.txt
  dup=$(cut -f1 /opt/pair_hashes_box.txt | sort | uniq -d | wc -l | tr -d ' ')
  aws s3 cp "$f" "s3://$S3_BUCKET/$S3_PREFIX/pairs/pair_hashes-$lbl.txt" --quiet || true
  echo "pair audit [$lbl]: $n pairs this batch, $(wc -l < /opt/pair_hashes_box.txt | tr -d ' ') box-cumulative, duplicates=$dup"
  if [ "$dup" -ne 0 ]; then
    printf '{"box":"%s","batch":"%s","duplicate_pairs":%s,"t":"%s"}\n' \
      "$BOX_TAG" "$lbl" "$dup" "$(date -u +%FT%TZ)" > /opt/PAIR_COLLISION
    aws s3 cp /opt/PAIR_COLLISION "s3://$S3_BUCKET/$S3_PREFIX/PAIR_COLLISION" || true
    cut -f1 /opt/pair_hashes_box.txt | sort | uniq -d | head -5
    echo "TEAM PAIR COLLISION on $BOX_TAG ($dup) -- draining this box" > /dev/console 2>/dev/null || true
    date -u +%FT%TZ > /opt/DRAIN
  fi
}

# ---------------------------------------------------------------- sync + hb
sync_out() {
  aws s3 sync "$OUT" "s3://$S3_BUCKET/$S3_PREFIX/out/" --quiet \
    --exclude "*/.work/*" --exclude "*.work*" || true
  aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/run.log" --quiet || true
}

# Snapshot the rung IN PROGRESS every sync cycle. /opt/CURRENT_RUNG holds
# "<lanes> <servers> <t_warm>" and exists only between the end of warm-up and
# the end of the rung, so partials are never published over warm-up data.
publish_partial() {
  local L K TW root
  [ -f /opt/CURRENT_RUNG ] || return 0
  read -r L K TW < /opt/CURRENT_RUNG || return 0
  root="$OUT/rung_$L"
  [ -d "$root" ] || return 0
  /opt/venv/bin/python /opt/rung_stat.py "$root" "$L" "$K" "$TW" "$(date +%s)" \
    "$INSTANCE_TYPE" "$NPROC" "$LANES_PER_SERVER" "$(lane_rss_kb)" \
    "$(cut -d' ' -f1 /proc/loadavg)" /dev/null /dev/null \
    "$OUT/rung_${L}_partial.json" >/dev/null 2>&1 || return 0
  aws s3 cp "$OUT/rung_${L}_partial.json" \
    "s3://$S3_BUCKET/$S3_PREFIX/out/rung_${L}_partial.json" --quiet || true
}
# `trap - ERR EXIT` on the FIRST line of every background subshell: belt and
# braces with finish()'s BASHPID guard. A helper loop must never be able to
# terminate the box.
( trap - ERR EXIT; while true; do sleep 60; publish_partial; sync_out; done ) &

CUR=/opt/CURRENT_ROOT
echo "$OUT" > "$CUR"
# WEDGED guard: a box that is READY but has produced nothing for >5 min is
# stuck, and must SAY SO rather than look like a slow box. Three C4b boxes sat
# wedged for 50 min and only a human noticed.
WEDGE_SINCE=0
( trap - ERR EXIT
  while true; do
    r=$(cat "$CUR" 2>/dev/null || echo "$OUT")
    # GEN BOXES ONLY. The trainer legitimately idles ~28 min per iteration
    # waiting on GEN_DONE markers, so "READY and no new games" is its NORMAL
    # state, not a wedge -- it wrote a false WEDGED at 21:14Z on iteration 0.
    if { [ "$MODE" = "gen" ] || [ "$MODE" = "v7farm" ]; } && [ -f /opt/READY ]; then
      g=$(games_done "$r")
      if [ "$g" -gt "${WEDGE_LAST:-0}" ]; then
        WEDGE_LAST="$g"; WEDGE_SINCE=$(date +%s)
      elif [ "$WEDGE_SINCE" -eq 0 ]; then
        WEDGE_SINCE=$(date +%s)
      elif [ $(( $(date +%s) - WEDGE_SINCE )) -gt 300 ] && [ ! -f /opt/WEDGED ]; then
        printf '{"box":"%s","t":"%s","games":%s,"stalled_s":%s}\n' "$BOX_TAG" \
          "$(date -u +%FT%TZ)" "$g" "$(( $(date +%s) - WEDGE_SINCE ))" > /opt/WEDGED
        aws s3 cp /opt/WEDGED "s3://$S3_BUCKET/$S3_PREFIX/WEDGED" --quiet || true
        echo "WEDGED: no new games for >5 min at $g games" > /dev/console 2>/dev/null || true
      fi
    fi
    printf '{"t":"%s","games":%s,"failures":%s,"load":%s,"mem_free_kb":%s,"rss_kb":%s,"root":"%s"}\n' \
      "$(date -u +%FT%TZ)" "$(games_done "$r")" "$(fails_done "$r")" \
      "$(cut -d' ' -f1 /proc/loadavg)" \
      "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" \
      "$(lane_rss_kb)" "$r" >> /opt/heartbeat.jsonl
    aws s3 cp /opt/heartbeat.jsonl "s3://$S3_BUCKET/$S3_PREFIX/heartbeat.jsonl" --quiet || true
    sleep 30
  done ) &

( trap - ERR EXIT
  while true; do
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

# ---------------------------------------------------------------- preflight
# ONE real net-vs-net game, then the whole downstream chain, BEFORE the ramp.
# Rationale: the first C4a box proved every import and still produced nothing,
# and a ramp that discovers a missing dependency at rung 3 has burnt an hour.
# This exercises, in one shot: node + the PS build, foul-play's poke_engine
# import in a CHILD process, torch + the net inside the lane (not just here),
# TRUESTATE_DIR, FP_LOCAL_LOGIN, row emission, DEBUG protocol frames, and the
# harvest -> validate -> tensorize chain the gen box owes the trainer.
# Skip marker keyed on the sha of BOTH the code bundle and this bootstrap --
# the preflight's own logic lives here, so a bootstrap change must re-verify
# even when the bundle is unchanged. Any new bundle runs the full preflight.
BUNDLE_SHA=$(cat /opt/code.tar.gz /root/bootstrap_rl.sh 2>/dev/null \
  | sha256sum | cut -c1-16)
PF_KEY="truestate/rl1/PREFLIGHT_OK_$BUNDLE_SHA"
if [ "$TEACHER" = "1" ]; then
  # TEACHER preflight. Runs on EVERY box, never skipped on a cached marker: it
  # costs ~40 s of a multi-hour run and it is the only thing standing between a
  # silent misconfiguration and a corpus that is discovered to be worthless
  # after the fact -- which is exactly how farm1 lost all 449,899 games to an
  # INFO log level. Each assertion below maps to a way this run can be silently
  # ruined, so each one is fatal.
  PRE="$OUT/preflight"; rm -rf "$PRE"; mkdir -p "$PRE/g0/rows"
  echo "=== teacher preflight: 1 game on :$BASE_PORT ($(date -u +%FT%TZ))"
  start_servers 1
  FP_LOCAL_LOGIN=1 /opt/venv/bin/python /opt/truestate/farm/run_farm.py \
    --out "$PRE/g0" --lanes 1 --games 1 --port "$BASE_PORT" \
    --timeout-s "$TIMEOUT_S" --emit-rows-dir "$PRE/g0/rows" \
    > "$LOGS/preflight.log" 2>&1 \
    || { echo "PREFLIGHT: game failed"; tail -40 "$LOGS/preflight.log"; exit 1; }
  stop_farm; stop_servers
  PF_LOG=$(ls "$PRE"/g0/*.p1.log.gz 2>/dev/null | head -1)
  [ -n "$PF_LOG" ] || { echo "PREFLIGHT: no game log produced"; exit 1; }
  # grep -c, never grep -q, on these pipes: pipefail + grep -q's early exit
  # SIGPIPEs zcat and inverts the check (learned the hard way on C4a).
  [ "$(zcat "$PF_LOG" | grep -c '^|')" -gt 0 ] \
    || { echo "PREFLIGHT: no PS protocol frames -- DEBUG logging is NOT on"; exit 1; }
  # "worlds=N waves=1" asserts BOTH halves of the teacher config at once: N
  # worlds were actually searched, AND the pool was wide enough to search them
  # in ONE wave (waves>1 means the pool is undersized and the worlds ran
  # sequentially at a fraction of the intended budget each).
  [ "$(zcat "$PF_LOG" | grep -c "Budget: wall=${FARM_SEARCH_MS}ms worlds=${FARM_WORLDS} waves=1")" -gt 0 ] \
    || { echo "PREFLIGHT: teacher is not ${FARM_SEARCH_MS}ms x ${FARM_WORLDS} worlds in 1 wave"
         zcat "$PF_LOG" | grep -m3 'Budget:' || true
         zcat "$PF_LOG" | grep -m3 'World cap:' || true; exit 1; }
  # the ROOT VALUE channel -- the whole point of v7's value targets. The POOLED
  # line is the target (one per decision, chance-weighted across worlds); the
  # per-world lines are diagnostics and must NOT be used as targets.
  [ "$(zcat "$PF_LOG" | grep -c 'RootValuePooled:')" -gt 0 ] \
    || { echo "PREFLIGHT: no RootValuePooled lines -- value targets unrecoverable"; exit 1; }
  # the net's OWN constants, not the champion's fallback (see the sidecar note)
  [ "$(zcat "$PF_LOG" | grep -c 'NN CONSTANTS: from valuenet_v6ref_nopuct.constants.json')" -gt 0 ] \
    || { echo "PREFLIGHT: constants sidecar NOT applied -- engine is on the wrong constants"
         zcat "$PF_LOG" | grep -m2 'NN CONSTANTS' || true; exit 1; }
  # teacher, not net: a truestate net on either side means this is not a v6 game
  [ "$(zcat "$PF_LOG" | grep -c 'truestate net chose')" -eq 0 ] \
    || { echo "PREFLIGHT: a truestate net played -- this is not a teacher game"; exit 1; }
  [ "$(zcat "$PF_LOG" | grep -c 'ARGMAX-ONLY selection')" -gt 0 ] \
    || { echo "PREFLIGHT: argmax-only / tera gate not active"; exit 1; }
  [ "$(ls "$PRE"/g0/*.teams.json 2>/dev/null | wc -l)" -ge 1 ] \
    || { echo "PREFLIGHT: no teams.json (reveal-head answer key missing)"; exit 1; }
  [ "$(find "$PRE/g0/rows" -name '*.rows.jsonl' | wc -l)" -ge 2 ] \
    || { echo "PREFLIGHT: infostate rows missing"; exit 1; }
  # per-decision alignment: rows and RootValue lines must be 1:1 or the value
  # target cannot be joined to the decision it belongs to
  PF_RV=$(zcat "$PF_LOG" | grep -c 'RootValuePooled:')
  PF_RW=$(wc -l < "$(find "$PRE/g0/rows" -path '*/p1/*' -name '*.rows.jsonl' | head -1)")
  [ "$PF_RV" -eq "$PF_RW" ] \
    || { echo "PREFLIGHT: RootValuePooled/rows misaligned ($PF_RV vs $PF_RW)"; exit 1; }
  # Multi-world must actually be POOLING, not degenerating to one world. The
  # per-world diagnostic fires once per searched world per decision, so
  # per_world > decisions proves real pooling happened.
  # Deliberately NOT `== decisions * FARM_WORLDS`: the number of SAMPLED worlds
  # varies per decision (observed 4 and 2 within one game), and a decision with
  # a fully-revealed opponent can have only one consistent world -- so exact
  # equality would fail on perfectly healthy games. The strict statement of
  # "2 worlds were configured and used" is the Budget/waves assertion above.
  PF_RVW=$(zcat "$PF_LOG" | grep -c 'RootValueWorld ')
  [ "$PF_RVW" -ge "$PF_RV" ] \
    || { echo "PREFLIGHT: per-world root values $PF_RVW < $PF_RV decisions"; exit 1; }
  if [ "$FARM_WORLDS" -gt 1 ] && [ "$PF_RVW" -le "$PF_RV" ]; then
    echo "PREFLIGHT: FARM_WORLDS=$FARM_WORLDS but no decision pooled >1 world"
    echo "  ($PF_RVW per-world lines for $PF_RV decisions)"; exit 1
  fi
  echo "PREFLIGHT OK (teacher): ${FARM_SEARCH_MS}ms x ${FARM_WORLDS} worlds/1 wave, DEBUG frames,"
  echo "  sidecar applied, $PF_RV pooled root values == $PF_RW rows ($PF_RVW per-world), teams + rows present"
  rm -rf "$PRE"
elif aws s3 ls "s3://$S3_BUCKET/$PF_KEY" >/dev/null 2>&1; then
  echo "=== preflight SKIPPED: bundle $BUNDLE_SHA already verified"
else
PRE="$OUT/preflight"
rm -rf "$PRE"; mkdir -p "$PRE/g0/rows"
echo "=== preflight: 1 game on :$BASE_PORT ($(date -u +%FT%TZ))"
start_servers 1
FARM_TRUESTATE_NET="$NET" FARM_TS_NET_B="$NET" FARM_NET_SIDE=a \
FARM_TS_TEMP="$TEMP" FP_LOCAL_LOGIN=1 \
  /opt/venv/bin/python /opt/truestate/farm/run_farm.py \
    --out "$PRE/g0" --lanes 1 --games 1 --port "$BASE_PORT" \
    --emit-rows-dir "$PRE/g0/rows" > "$LOGS/preflight.log" 2>&1 \
  || { echo "PREFLIGHT: game failed"; tail -40 "$LOGS/preflight.log"; exit 1; }
stop_farm; stop_servers
[ "$(cat "$PRE"/g0/manifest.jsonl 2>/dev/null | wc -l)" -ge 1 ] \
  || { echo "PREFLIGHT: no finished game"; tail -40 "$LOGS/preflight.log"; exit 1; }
PF_LOG=$(ls "$PRE"/g0/*.p1.log.gz 2>/dev/null | head -1)
[ -n "$PF_LOG" ] && [ "$(zcat "$PF_LOG" | grep -c '^|')" -gt 0 ] \
  || { echo "PREFLIGHT: no PS protocol frames -- DEBUG logging is not on"; exit 1; }
# grep -c, never grep -q, on a pipe: `set -o pipefail` is on, and `grep -q`
# exits at the first match, which SIGPIPEs zcat and makes the whole pipeline
# report failure. That inverted this very check and failed a box whose net had
# just chosen 24 moves correctly.
[ "$(zcat "$PF_LOG" | grep -c 'truestate net chose')" -gt 0 ] || {
  echo "PREFLIGHT: the net never chose a move (search fallback!)"
  # dump everything needed to pin this in ONE cycle: the fallback's own
  # exception repr is logged by run_battle.py as "truestate net failed (...)"
  echo "--- net/error lines from $PF_LOG ---"
  zcat "$PF_LOG" | grep -iE "truestate|Traceback|ImportError|ModuleNotFound|Error" \
    | head -40 || true
  echo "--- net-flag mentions in log ---"
  zcat "$PF_LOG" | grep -ic "truestate-net" || true
  echo "--- preflight.log tail ---"; tail -30 "$LOGS/preflight.log" || true
  # keep the game logs so they ride along in FAILED_logs.tar.gz
  cp "$PRE"/g0/*.log.gz "$LOGS/" 2>/dev/null || true
  exit 1; }
/opt/venv/bin/python /opt/truestate/harvest.py "$PRE" "$PRE/shards" \
  --only-ckpt "$(basename "$NET")" > "$LOGS/preflight_harvest.log" 2>&1 \
  || { echo "PREFLIGHT: harvest failed"; tail -20 "$LOGS/preflight_harvest.log"; exit 1; }
/opt/venv/bin/python /opt/truestate/validate_shards.py "$PRE/shards" --jobs 2 \
  > "$LOGS/preflight_validate.log" 2>&1 \
  || { echo "PREFLIGHT: validate_shards FAILED"; cat "$LOGS/preflight_validate.log"; exit 1; }
/opt/venv/bin/python /opt/truestate/tensorize_shards.py "$PRE/shards" "$PRE/tshards" \
  --jobs 2 > "$LOGS/preflight_tensorize.log" 2>&1 \
  || { echo "PREFLIGHT: tensorize failed"; tail -20 "$LOGS/preflight_tensorize.log"; exit 1; }
echo "PREFLIGHT OK: $(tail -1 "$LOGS/preflight_harvest.log")"
rm -rf "$PRE"
echo "$BUNDLE_SHA $(date -u +%FT%TZ)" > /opt/PREFLIGHT_OK
aws s3 cp /opt/PREFLIGHT_OK "s3://$S3_BUCKET/$PF_KEY" || true
fi

# READY records the BUNDLE SHA: with long-lived boxes and mid-run repacks, "which
# code is this box actually running" is the question that matters, and it must be
# answerable from S3 without ssh.
printf '{"box":"%s","bundle_sha":"%s","mode":"%s","lanes":%s,"t":"%s"}\n' \
  "$BOX_TAG" "$BUNDLE_SHA" "$MODE" "$LANES" "$(date -u +%FT%TZ)" > /opt/READY
aws s3 cp /opt/READY "s3://$S3_BUCKET/$S3_PREFIX/READY"

# ---------------------------------------------------------------- run
if [ "$MODE" = "c4a" ]; then
  RES=/opt/c4a_result.json
  RUNGJL=/opt/c4a_rungs.jsonl
  : > "$RUNGJL"
  for L in $RUNGS; do
    K=$(( (L + LANES_PER_SERVER - 1) / LANES_PER_SERVER ))
    ROOT="$OUT/rung_$L"
    rm -rf "$ROOT"; mkdir -p "$ROOT"; echo "$ROOT" > "$CUR"
    echo "=== rung $L lanes / $K servers ($(date -u +%FT%TZ))"
    stop_farm; stop_servers          # every rung starts on FRESH PS servers
    start_servers "$K"
    start_farm "$L" "$K" "$ROOT" 1000000 "$NET" "$NET" a
    sleep "$WARM_SECONDS"
    : > "$ROOT/.warm_counts"
    for d in "$ROOT"/g*; do
      [ -d "$d" ] || continue
      echo "$(basename "$d") $(wc -l < "$d/manifest.jsonl" 2>/dev/null || echo 0)" \
        >> "$ROOT/.warm_counts"
    done
    T_WARM=$(date +%s)
    echo "$L $K $T_WARM" > /opt/CURRENT_RUNG      # arms publish_partial
    sleep $((RUNG_SECONDS - WARM_SECONDS))
    T_END=$(date +%s); RSS=$(lane_rss_kb); LOAD=$(cut -d' ' -f1 /proc/loadavg)
    rm -f /opt/CURRENT_RUNG                       # disarms it before teardown
    stop_farm; stop_servers
    /opt/venv/bin/python /opt/rung_stat.py "$ROOT" "$L" "$K" \
      "$T_WARM" "$T_END" "$INSTANCE_TYPE" "$NPROC" "$LANES_PER_SERVER" \
      "$RSS" "$LOAD" "$RES" "$RUNGJL"
    # pair uniqueness is reported at EVERY canary rung, not just in production:
    # a density that only collides under load must be caught while it is still
    # one box, not after the fleet has written it into the corpus
    [ "$TEACHER" = "1" ] && pair_audit "$ROOT" "rung$L" || true
    aws s3 cp "$RES" "s3://$S3_BUCKET/$S3_PREFIX/c4a_result.json"
    aws s3 cp "$RUNGJL" "s3://$S3_BUCKET/$S3_PREFIX/c4a_rungs.jsonl"
    aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/run.log" || true
    [ -f /opt/DRAIN ] && { echo "DRAIN -- stopping ramp"; break; } || true
  done
  for f in "$LOGS"/farm_g*.log "$LOGS"/ps_*.log; do
    [ -f "$f" ] && aws s3 cp "$f" "s3://$S3_BUCKET/$S3_PREFIX/logs/$(basename "$f")" || true
  done
  touch /opt/C4A_DONE
  aws s3 cp /opt/C4A_DONE "s3://$S3_BUCKET/$S3_PREFIX/C4A_DONE"

elif [ "$MODE" = "v7farm" ]; then
  # ---------------------------------------------------------------- V7 FARM
  # Steady teacher-game production in BATCHES. A batch is the unit of three
  # different guarantees at once (see BATCH_GAMES): fresh PS servers, a team-pair
  # audit, and a verified sync followed by a local prune that keeps the 60 s sync
  # cycle from degrading the way farm1's did.
  K=$(( (LANES + LANES_PER_SERVER - 1) / LANES_PER_SERVER ))
  echo "$OUT" > "$CUR"          # cumulative, so games_done() never goes backwards
  : > /opt/pair_hashes_box.txt
  B=0
  while true; do
    if [ -f /opt/DRAIN ]; then echo "DRAIN set -- stopping cleanly"; break; fi
    # Run-wide kill switch, checked once per batch (one cheap LIST). This is how
    # the supervisor stops the WHOLE fleet on a cross-box team-pair collision --
    # a defect no single box can detect, since a box cannot see another box's
    # teams. Also the manual abort handle.
    if aws s3 ls "s3://$S3_BUCKET/$S3_RUN/HALT" >/dev/null 2>&1; then
      echo "HALT set run-wide -- draining"; date -u +%FT%TZ > /opt/DRAIN; continue
    fi
    G=$(games_done "$OUT")
    if [ "$GAMES_TARGET" -gt 0 ] && [ "$G" -ge "$GAMES_TARGET" ]; then
      echo "target reached: $G >= $GAMES_TARGET"; break
    fi
    N="$BATCH_GAMES"
    if [ "$GAMES_TARGET" -gt 0 ] && [ $((G + N)) -gt "$GAMES_TARGET" ]; then
      N=$((GAMES_TARGET - G))
    fi
    PER=$(( (N + K - 1) / K ))
    ROOT="$OUT/b$(printf '%03d' "$B")"
    mkdir -p "$ROOT"
    echo "=== batch $B: $N games ($PER/group x $K groups), done=$G/$GAMES_TARGET ($(date -u +%FT%TZ))"
    stop_farm; stop_servers; start_servers "$K"
    start_farm "$LANES" "$K" "$ROOT" "$PER" "$NET" "$NET" a
    wait_farm
    stop_farm; stop_servers

    BG=$(cat "$ROOT"/g*/manifest.jsonl 2>/dev/null | wc -l | tr -d ' ')
    BF=$(cat "$ROOT"/g*/failures.jsonl 2>/dev/null | wc -l | tr -d ' ')
    echo "batch $B done: games=$BG failures=$BF"

    # VERIFIED sync BEFORE pruning: the prune below is irreversible, so a failed
    # sync must stop the box rather than delete the only copy of a batch.
    aws s3 sync "$ROOT" "s3://$S3_BUCKET/$S3_PREFIX/out/$(basename "$ROOT")/" \
      --quiet --exclude "*/.work/*" --exclude "*.work*" \
      || { echo "batch $B sync FAILED -- refusing to prune"; exit 1; }

    pair_audit "$ROOT" "b$(printf '%03d' "$B")"

    # Prune the bulk artifacts now that S3 has them; keep manifest/failures so
    # games_done() stays cumulative and the heartbeat keeps counting up.
    find "$ROOT" \( -name '*.log.gz' -o -name '*.teams.json' \) -delete 2>/dev/null || true
    rm -rf "$ROOT"/g*/rows 2>/dev/null || true

    # ROLLING FAILURE-RATE SELF-DRAIN (postmortem fix 6). farm1 ran at a 19.9%
    # failure rate for over two hours and nobody knew until the post-mortem.
    if [ $((BF + BG)) -gt 0 ] && \
       /opt/venv/bin/python -c "import sys;sys.exit(0 if $BF/($BF+$BG) > 0.02 else 1)"; then
      printf '{"box":"%s","batch":%s,"games":%s,"failures":%s,"t":"%s"}\n' \
        "$BOX_TAG" "$B" "$BG" "$BF" "$(date -u +%FT%TZ)" > /opt/FAILRATE
      aws s3 cp /opt/FAILRATE "s3://$S3_BUCKET/$S3_PREFIX/FAILRATE" || true
      echo "FAILURE RATE >2% ($BF/$((BF+BG))) -- self-draining" > /dev/console 2>/dev/null || true
      echo "FAILURE RATE >2% ($BF/$((BF+BG))) -- self-draining"
      date -u +%FT%TZ > /opt/DRAIN
    fi
    B=$((B + 1))
  done
  sync_out
  for f in "$LOGS"/farm_g*.log; do
    [ -f "$f" ] && aws s3 cp "$f" "s3://$S3_BUCKET/$S3_PREFIX/logs/$(basename "$f")" --quiet || true
  done
  aws s3 cp /opt/pair_hashes_box.txt \
    "s3://$S3_BUCKET/$S3_PREFIX/pair_hashes_box.txt" --quiet || true
  printf '{"box":"%s","games":%s,"batches":%s,"t":"%s"}\n' \
    "$BOX_TAG" "$(games_done "$OUT")" "$B" "$(date -u +%FT%TZ)" > /opt/DRAINED
  aws s3 cp /opt/DRAINED "s3://$S3_BUCKET/$S3_PREFIX/DRAINED"
  echo "V7FARM DONE $BOX_TAG: $(games_done "$OUT") games in $B batches"

elif [ "$MODE" = "gen" ]; then
  # ---------------------------------------------------------------- GEN box
  # PERSISTENT across iterations: boot costs ~6 min and must be paid ONCE, not
  # once per iteration. The trainer publishes each iteration's GO.json, so the
  # box just waits for the next one.
  for IT in $(seq "${ITER_START:-0}" "${ITER_END:-0}"); do
  ITER_PREFIX="$S3_RUN/iter$(printf '%04d' "$IT")"
  echo "=== gen box $BOX_TAG waiting for GO at $ITER_PREFIX/GO.json"
  for t in $(seq 1 240); do
    aws s3 cp "s3://$S3_BUCKET/$ITER_PREFIX/GO.json" /opt/GO.json >/dev/null 2>&1 && break
    sleep 10
  done
  [ -s /opt/GO.json ] || { echo "no GO marker after 40 min"; exit 1; }
  cat /opt/GO.json

  mkdir -p /opt/ckpts
  CUR_KEY=$(/opt/venv/bin/python -c "import json;print(json.load(open('/opt/GO.json'))['ckpt_key'])")
  aws s3 cp "s3://$S3_BUCKET/$CUR_KEY" "/opt/ckpts/$(basename "$CUR_KEY")"
  for k in $(/opt/venv/bin/python -c "import json;print(' '.join(json.load(open('/opt/GO.json')).get('opponents',[])))"); do
    aws s3 cp "s3://$S3_BUCKET/$k" "/opt/ckpts/$(basename "$k")"
  done
  CUR_CKPT="/opt/ckpts/$(basename "$CUR_KEY")"
  ANCHOR_BASE=$(/opt/venv/bin/python -c "import json,os;print(os.path.basename(json.load(open('/opt/GO.json')).get('anchor_key','')))")

  # the opponent mix is computed by the SAME planner the local driver uses --
  # one implementation of the 50/30/20 split, not a bash restatement of it
  /opt/venv/bin/python - "$CUR_CKPT" > /opt/plan.txt <<'PYEOF'
import json, os, sys
sys.path.insert(0, "/opt/truestate/rl")
from iterate import plan
go = json.load(open("/opt/GO.json"))
opps = [os.path.join("/opt/ckpts", os.path.basename(k)) for k in go.get("opponents", [])]
for g, opp, n, side in plan(int(go["games_per_box"]), float(go.get("self_frac", 0.75)),
                            opps, go.get("weights")):
    print(g, opp or sys.argv[1], n, side)
PYEOF
  cat /opt/plan.txt

  ROOT="$OUT/iter$IT"; rm -rf "$ROOT"; mkdir -p "$ROOT"; echo "$ROOT" > "$CUR"
  SHARDS="/opt/shards$IT"
  K=$(( (LANES + LANES_PER_SERVER - 1) / LANES_PER_SERVER ))
  while read -r G OPP N SIDE; do
    [ -n "${G:-}" ] || continue
    echo "--- batch $G: $N games vs $(basename "$OPP"), ours=side $SIDE"
    # FRESH servers per BATCH, not just per iteration: a batch ends by SIGKILLing
    # its lanes, and a killed lane poisons its username on a live PS server (C3:
    # 1 ok / 6 timeouts on a poisoned lane). Restarting is ~20 s against a batch
    # of many minutes.
    stop_farm; stop_servers; start_servers "$K"
    PER=$(( (N + K - 1) / K ))
    start_farm "$LANES" "$K" "$ROOT/$G" "$PER" "$CUR_CKPT" "$OPP" "$SIDE"
    wait_farm
  done < /opt/plan.txt
  stop_farm; stop_servers
  echo "gen finished: $(cat "$ROOT"/*/g*/manifest.jsonl 2>/dev/null | wc -l) games"

  # ---- on-box harvest (on-policy only) -> validate -> upload jsonl ONLY
  /opt/venv/bin/python /opt/truestate/harvest.py "$ROOT" "$SHARDS" \
    --only-ckpt "$(basename "$CUR_CKPT")" \
    --pair-hashes /opt/pair_hashes.txt \
    ${ANCHOR_BASE:+--anchor-ckpt $ANCHOR_BASE} | tee /opt/harvest_out.txt
  # harvest also prints [warn] lines, so take the LAST json object, not the file
  grep '^{' /opt/harvest_out.txt | tail -1 > /opt/harvest_stats.json

  # TEAM-PAIR GATE (Sally 2026-08-11): every game must use freshly generated
  # teams and no (p1,p2) pair may EVER repeat. At randbats' team-space size a
  # collision is a PRNG seeding defect by definition, never chance -- and this
  # box restarts its PS servers once per batch, so reseeding happens constantly.
  # Farm1 baseline: 0 duplicate pairs across 451k games.
  DUPS=$(/opt/venv/bin/python -c "import json;print(json.load(open('/opt/harvest_stats.json')).get('duplicate_pairs',0))")
  if [ "$DUPS" -ne 0 ]; then
    echo "TEAM PAIR COLLISION on this box: $DUPS duplicate pairs -- FAILING GEN"
    cp /opt/harvest_stats.json /opt/GEN_FAILED
    aws s3 cp /opt/GEN_FAILED "s3://$S3_BUCKET/$ITER_PREFIX/GEN_FAILED_$BOX_TAG" || true
    aws s3 cp /opt/pair_hashes.txt \
      "s3://$S3_BUCKET/$ITER_PREFIX/shards/$BOX_TAG/pair_hashes.txt" || true
    exit 1
  fi
  echo "team-pair gate OK: $(wc -l < /opt/pair_hashes.txt) pairs, 0 duplicates"
  /opt/venv/bin/python /opt/truestate/validate_shards.py "$SHARDS" --jobs 4
  # jsonl only: tensors are 30x larger and the trainer re-encodes on arrival
  aws s3 cp "$SHARDS" "s3://$S3_BUCKET/$ITER_PREFIX/shards/$BOX_TAG/" \
    --recursive --exclude "*" --include "*.jsonl.gz"
  aws s3 cp /opt/harvest_stats.json \
    "s3://$S3_BUCKET/$ITER_PREFIX/shards/$BOX_TAG/harvest_stats.json"
  aws s3 cp /opt/pair_hashes.txt \
    "s3://$S3_BUCKET/$ITER_PREFIX/shards/$BOX_TAG/pair_hashes.txt"

  # ---- ONE games tar per box (object counts killed farm1: 5.23 objects/game)
  tar czf "/opt/games-$BOX_TAG.tar.gz" -C "$ROOT" . 2>/dev/null || true
  aws s3 cp "/opt/games-$BOX_TAG.tar.gz" \
    "s3://$S3_BUCKET/$ITER_PREFIX/games/games-$BOX_TAG.tar.gz"

  echo "{\"box\":\"$BOX_TAG\",\"t\":\"$(date -u +%FT%TZ)\"}" > /opt/GEN_DONE
  aws s3 cp /opt/GEN_DONE "s3://$S3_BUCKET/$ITER_PREFIX/GEN_DONE_$BOX_TAG"
  echo "GEN DONE $BOX_TAG iter=$IT"
  rm -rf "$ROOT" "$SHARDS"          # disk is finite over 3 iterations
  done

elif [ "$MODE" = "trainer" ]; then
  # ---------------------------------------------------------------- TRAINER
  # Assert the CONTRACT before waiting on anything. A trainer that boots from a
  # bundle predating a flag it will use discovers that only after the gen fleet
  # has finished -- exactly what happened here: 50 min of waiting, a clean
  # 112k-row tensorize, then `unrecognized arguments: --resume`. Fail at boot.
  /opt/venv/bin/python /opt/truestate/train.py --help > /tmp/train_help.txt 2>&1 || true
  for f in --rl --init --resume --shards --out --threads; do
    grep -q -- "$f" /tmp/train_help.txt || {
      echo "STALE BUNDLE: train.py has no $f (bundle_sha=$BUNDLE_SHA)"
      echo "{\"missing\":\"$f\",\"bundle_sha\":\"$BUNDLE_SHA\"}" > /opt/STALE_BUNDLE
      aws s3 cp /opt/STALE_BUNDLE "s3://$S3_BUCKET/$S3_PREFIX/STALE_BUNDLE" || true
      exit 1; }
  done
  /opt/venv/bin/python /opt/truestate/duel.py --help >/dev/null 2>&1 \
    && grep -q -- "--net-b" <(/opt/venv/bin/python /opt/truestate/duel.py --help 2>&1) \
    || { echo "STALE BUNDLE: duel.py has no --net-b"; exit 1; }
  echo "bundle contract OK (sha=$BUNDLE_SHA)"
  # one PS server for every anchor duel: usernames are unique per attempt now,
  # so a long-lived server cannot be poisoned and need not be restarted.
  start_servers 1 || true
  for IT in $(seq "${ITER_START:-0}" "${ITER_END:-0}"); do
  ITER_PREFIX="$S3_RUN/iter$(printf '%04d' "$IT")"
  # The GO is the AUTHORITY on how many boxes this iteration has. Reading it
  # here (not from a boot-time env) is what lets the fleet grow mid-run: the
  # iteration that was planned for 5 boxes still waits for 5, and the next one
  # waits for however many its GO says.
  for t in $(seq 1 180); do
    aws s3 cp "s3://$S3_BUCKET/$ITER_PREFIX/GO.json" /opt/GO_TRAIN.json >/dev/null 2>&1 && break
    sleep 10
  done
  [ -s /opt/GO_TRAIN.json ] || { echo "trainer: no GO for iter $IT"; exit 1; }
  N_WAIT=$(/opt/venv/bin/python -c "import json;print(int(json.load(open('/opt/GO_TRAIN.json')).get('n_boxes',$N_BOXES)))")
  # DYNAMIC wait: 2.5x the expected generation time for THIS iteration's
  # games-per-box, at the C4a-measured 3,452 games/hr/box. A fixed 30 min made
  # one reclaimed box stall a 9-minute iteration for half an hour; as the fleet
  # grows and per-box work shrinks, the cap has to shrink with it.
  GPB=$(/opt/venv/bin/python -c "import json;print(int(json.load(open('/opt/GO_TRAIN.json')).get('games_per_box',1000)))")
  # floor max(4 min, 2x expected): at 2k-game iterations expected gen is ~2 min,
  # so a 10-min floor would dominate the entire iteration wall.
  TICKS=$(/opt/venv/bin/python -c "print(max(12, int(2.0*$GPB/3452.0*3600/20)))")
  [ -n "${GEN_WAIT_TICKS:-}" ] && TICKS="$GEN_WAIT_TICKS"
  echo "=== trainer iter $IT waiting for $N_WAIT GEN_DONE markers"
  echo "    games/box=$GPB expected_gen=$(( GPB * 3600 / 3452 / 60 ))min cap=$(( TICKS * 20 / 60 ))min"
  # COLD START: the cap measures GENERATION, so it must not start ticking while
  # a freshly launched fleet is still installing node and building Showdown. The
  # timer restarts at the FIRST marker; until then only a generous outer bound
  # applies. A trainer once timed out during its own fleet's boot window and
  # then "proceeded with 0/16" into a no-shards death.
  FIRST=0; ELAPSED=0
  for t in $(seq 1 $(( TICKS * 4 + 60 ))); do
    n=$(aws s3 ls "s3://$S3_BUCKET/$ITER_PREFIX/" 2>/dev/null | grep -c "GEN_DONE_" || true)
    f=$(aws s3 ls "s3://$S3_BUCKET/$ITER_PREFIX/" 2>/dev/null | grep -c "GEN_FAILED" || true)
    if [ "$n" -gt 0 ] && [ "$FIRST" -eq 0 ]; then
      FIRST=1; ELAPSED=0; echo "  first marker seen -- generation clock starts now"
    fi
    echo "  gen_done=$n/$N_WAIT gen_failed=$f (first=$FIRST elapsed=$ELAPSED/$TICKS)"
    [ "$n" -ge "$N_WAIT" ] && break
    [ "$FIRST" -eq 1 ] && ELAPSED=$((ELAPSED + 1))
    [ "$FIRST" -eq 1 ] && [ "$ELAPSED" -ge "$TICKS" ] && break
    sleep 20
  done
  # QUORUM FLOOR: proceeding with a minority of boxes is not degraded operation,
  # it is training on the wrong dataset. Below half, fail loudly instead.
  MINQ=$(( (N_WAIT + 1) / 2 ))
  if [ "$n" -lt "$MINQ" ]; then
    echo "GEN QUORUM FAILURE: only $n/$N_WAIT boxes reported (floor $MINQ)"
    printf '{"iter":%s,"gen_done":%s,"needed":%s,"floor":%s}\n' "$IT" "$n" "$N_WAIT" "$MINQ" > /opt/GEN_QUORUM_FAILED
    aws s3 cp /opt/GEN_QUORUM_FAILED "s3://$S3_BUCKET/$ITER_PREFIX/GEN_QUORUM_FAILED" || true
    aws s3 cp /root/run.log "s3://$S3_BUCKET/$ITER_PREFIX/HALTED.log" || true
    exit 1
  fi
  [ "$n" -ge "$N_WAIT" ] || echo "WARNING: proceeding with $n/$N_WAIT boxes (>= floor $MINQ)"

  rm -rf /opt/shards_in /opt/shards /opt/tshards
  aws s3 cp "s3://$S3_BUCKET/$ITER_PREFIX/shards/" /opt/shards_in/ --recursive
  # flatten: every box names its shards shard-0000.jsonl.gz, so a flat copy
  # would have them overwrite each other
  mkdir -p /opt/shards; i=0
  for f in /opt/shards_in/*/*.jsonl.gz; do
    [ -f "$f" ] || continue
    cp "$f" "$(printf '/opt/shards/shard-%04d.jsonl.gz' "$i")"; i=$((i + 1))
  done
  echo "pulled $i jsonl shards"
  [ "$i" -gt 0 ] || { echo "no shards to train on"; exit 1; }

  CUR_KEY=$(/opt/venv/bin/python -c "import json;print(json.load(open('/opt/GO_TRAIN.json'))['ckpt_key'])")
  mkdir -p /opt/ckpts
  aws s3 cp "s3://$S3_BUCKET/$CUR_KEY" "/opt/ckpts/$(basename "$CUR_KEY")"
  ANCHOR_KEY=$(/opt/venv/bin/python -c "import json;print(json.load(open('/opt/GO_TRAIN.json')).get('anchor_key',''))")
  [ -n "$ANCHOR_KEY" ] && aws s3 cp "s3://$S3_BUCKET/$ANCHOR_KEY" "/opt/ckpts/$(basename "$ANCHOR_KEY")"

  # ---- RUN-WIDE TEAM-PAIR GATE, before a single gradient step.
  # Per-box audits cannot see a pair repeated ACROSS boxes or ACROSS iterations,
  # which is exactly the case a per-night fleet of reseeding servers can produce.
  # The accumulated set lives in the run prefix and grows by one iteration at a
  # time (160k hashes ~ 7 MB for the whole run).
  RUNSET=/opt/pair_hashes_all.txt
  aws s3 cp "s3://$S3_BUCKET/$S3_RUN/pair_hashes_all.txt" "$RUNSET" 2>/dev/null || : > "$RUNSET"
  aws s3 cp "s3://$S3_BUCKET/$ITER_PREFIX/shards/" /opt/pairs_in/ --recursive \
    --exclude "*" --include "*pair_hashes.txt" 2>/dev/null || true
  cat /opt/pairs_in/*/pair_hashes.txt > /opt/pairs_iter.txt 2>/dev/null || : > /opt/pairs_iter.txt
  /opt/venv/bin/python - "$RUNSET" /opt/pairs_iter.txt > /opt/pair_gate.json <<'PYEOF'
import json, sys
prev_path, iter_path = sys.argv[1], sys.argv[2]
prev = {}
for line in open(prev_path, errors="replace"):
    p = line.split("\t")
    if p and p[0].strip():
        prev[p[0].strip()] = (p[1].strip() if len(p) > 1 else "?")
seen, within, against = {}, [], []
n = 0
for line in open(iter_path, errors="replace"):
    p = line.split("\t")
    if not p or not p[0].strip():
        continue
    h, gid = p[0].strip(), (p[1].strip() if len(p) > 1 else "?")
    n += 1
    if h in seen:
        within.append((gid, seen[h]))
    elif h in prev:
        against.append((gid, prev[h]))
    else:
        seen[h] = gid
print(json.dumps({"pairs_this_iter": n, "unique_this_iter": len(seen),
                  "collisions_within_iter": len(within),
                  "collisions_vs_run": len(against),
                  "examples": (within + against)[:5],
                  "run_set_before": len(prev)}))
PYEOF
  cat /opt/pair_gate.json
  aws s3 cp /opt/pair_gate.json "s3://$S3_BUCKET/$ITER_PREFIX/pair_gate.json" || true
  BAD=$(/opt/venv/bin/python -c "import json;d=json.load(open('/opt/pair_gate.json'));print(d['collisions_within_iter']+d['collisions_vs_run'])")
  if [ "$BAD" -ne 0 ]; then
    echo "TEAM PAIR COLLISION across the run ($BAD)"
    aws s3 cp /opt/pair_gate.json "s3://$S3_BUCKET/$ITER_PREFIX/PAIR_COLLISION" || true
    [ "$PAIR_GATE_BLOCKING" = "1" ] && exit 1 || echo "PAIR_GATE_BLOCKING=0: logging only"
  fi
  cat "$RUNSET" /opt/pairs_iter.txt | sort -u > /opt/pair_hashes_next.txt
  aws s3 cp /opt/pair_hashes_next.txt "s3://$S3_BUCKET/$S3_RUN/pair_hashes_all.txt"
  echo "run-wide team-pair gate OK"

  # tensorize HERE (jsonl ships, trainer re-encodes: 30x smaller on the wire)
  /opt/venv/bin/python /opt/truestate/tensorize_shards.py /opt/shards /opt/tshards \
    --jobs $((NPROC / 2))
  GO_LR=$(/opt/venv/bin/python -c "import json;print(json.load(open('/opt/GO_TRAIN.json')).get('rl_lr','') or '${RL_LR:-}')")
  rm -rf /opt/train
  /opt/venv/bin/python /opt/truestate/train.py --rl \
    --init "/opt/ckpts/$(basename "$CUR_KEY")" --shards /opt/tshards \
    --out /opt/train --threads "$NPROC" --device cpu --resume \
    ${GO_LR:+--rl-lr $GO_LR}
  aws s3 cp /opt/train/ckpt.pt "s3://$S3_BUCKET/$ITER_PREFIX/ckpt.pt"
  aws s3 cp /opt/train/metrics.json "s3://$S3_BUCKET/$ITER_PREFIX/metrics.json"

  # entropy collapse alarm (RL_LOOP_SPEC: floor 0.55 nats for run 1)
  ENT=$(/opt/venv/bin/python -c "import json;print(json.load(open('/opt/train/metrics.json'))['policy_entropy'])")
  echo "policy_entropy=$ENT (floor 0.55)"
  if /opt/venv/bin/python -c "import sys;sys.exit(0 if float('$ENT')<0.55 else 1)"; then
    echo "{\"entropy\":$ENT}" > /opt/ENTROPY_ALARM
    aws s3 cp /opt/ENTROPY_ALARM "s3://$S3_BUCKET/$ITER_PREFIX/ENTROPY_ALARM"
    echo "ENTROPY ALARM: $ENT < 0.55"
  fi

  # ---- KL HARD HALT. An alarm that only prints is not an alarm: iteration 0
  # hit KL=0.5985 (6x the 0.10 bar), published TRAIN_DONE anyway, and issued the
  # next GO from a checkpoint whose entropy had fallen 1.36 -> 0.96 in one pass.
  # Halting means: no TRAIN_DONE, no next GO, loud marker, loop stops.
  KLV=$(/opt/venv/bin/python -c "import json;print(json.load(open('/opt/train/metrics.json')).get('kl_new_old',0))")
  if /opt/venv/bin/python -c "import sys;sys.exit(0 if float('$KLV')>${KL_HALT:-0.10} else 1)"; then
    echo "KL HARD ALARM: $KLV > ${KL_HALT:-0.10} -- HALTING (no TRAIN_DONE, no next GO)"
    cp /opt/train/metrics.json /opt/KL_ALARM
    aws s3 cp /opt/KL_ALARM "s3://$S3_BUCKET/$ITER_PREFIX/KL_ALARM" || true
    aws s3 cp /opt/train/ckpt.pt "s3://$S3_BUCKET/$ITER_PREFIX/ckpt_UNPUBLISHED.pt" || true
    aws s3 cp /root/run.log "s3://$S3_BUCKET/$ITER_PREFIX/HALTED.log" || true
    break
  fi

  # ---- publish the NEXT iteration's GO immediately, BEFORE the duel: the duel
  # is a measurement, not a dependency, so generation for iter N+1 starts while
  # iter N is still being scored. The trainer is the supervisor.
  if [ "$IT" -lt "${ITER_END:-0}" ]; then
    NXT="$S3_RUN/iter$(printf '%04d' $((IT + 1)))"
    /opt/venv/bin/python - "$IT" "$NXT" <<'PYEOF' > /opt/GO_NEXT.json
import json, os, sys
it, nxt = int(sys.argv[1]), sys.argv[2]
go = json.load(open("/opt/GO_TRAIN.json"))
go["iter"] = it + 1
go["ckpt_key"] = "%s/iter%04d/ckpt.pt" % (os.environ["S3_RUN"], it)
# opponent pool: the BC anchor plus the policy we just replaced (last <=5)
pool = [go.get("anchor_key")] + [go["ckpt_key"]]
go["opponents"] = [p for p in pool if p]
go["weights"] = [0.125, 0.125][: len(go["opponents"])]
go["self_frac"] = 0.75
nb = int(os.environ.get("NEXT_N_BOXES") or go.get("n_boxes", 1))
tot = int(os.environ.get("TOTAL_GAMES") or (int(go["games_per_box"]) * int(go.get("n_boxes", 1))))
go["n_boxes"] = nb
go["games_per_box"] = -(-tot // nb)          # ceil, so the total never undershoots
# ONLY-DECREASE lr controller: carry the trainer's decision forward
m = json.load(open("/opt/train/metrics.json"))
go["rl_lr"] = m.get("lr_next") or m.get("lr")
print(json.dumps(go))
PYEOF
    aws s3 cp /opt/GO_NEXT.json "s3://$S3_BUCKET/$NXT/GO.json"
    cp /opt/GO_NEXT.json /opt/GO_TRAIN.json
    echo "published GO for iter $((IT + 1))"
  fi

  # ---- anchor duel, OVERLAPPED with the next iteration's generation
  if [ -n "$ANCHOR_KEY" ]; then
    cp /opt/train/ckpt.pt "/opt/ckpt_iter$IT.pt"
    ( trap - ERR EXIT
      /opt/venv/bin/python /opt/truestate/duel.py \
        --pairs "${DUEL_PAIRS:-40}" --net "/opt/ckpt_iter$IT.pt" \
        --net-b "/opt/ckpts/$(basename "$ANCHOR_KEY")" \
        --ms 50 --worlds 1 --lanes "${DUEL_LANES:-10}" --port "$BASE_PORT" \
        --out "/opt/eval$IT" > "$LOGS/duel$IT.log" 2>&1
      # Duel teams must be provably out-of-sample: emit the SAME sha1 pair hash
      # harvest uses, so the duel pool can be intersected with the training pool
      # rather than argued about by construction.
      /opt/venv/bin/python - "/opt/eval$IT" > "/opt/eval$IT/duel_pair_hashes.txt" <<'PFEOF'
import glob, hashlib, json, os, sys
def species(side):
    if isinstance(side, dict): side = side.get("team") or []
    out = []
    for m in side or []:
        out.append(m if isinstance(m, str) else (m.get("species") or m.get("name") or ""))
    return [x for x in out if x]
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.teams.json"))):
    try: b = json.load(open(p))
    except Exception: continue
    p1, p2 = species(b.get("p1")), species(b.get("p2"))
    if not p1 or not p2: continue
    h = hashlib.sha1(json.dumps([sorted(p1), sorted(p2)], sort_keys=True).encode()).hexdigest()
    print("%s\t%s" % (h, os.path.basename(p)[:-len(".teams.json")]))
PFEOF
      aws s3 cp "/opt/eval$IT/duel_pair_hashes.txt" \
        "s3://$S3_BUCKET/$ITER_PREFIX/eval/duel_pair_hashes.txt" || true
      aws s3 cp "/opt/eval$IT/duel_result.json" \
        "s3://$S3_BUCKET/$ITER_PREFIX/eval/anchor.json" || true
      aws s3 cp "$LOGS/duel$IT.log" \
        "s3://$S3_BUCKET/$ITER_PREFIX/eval/duel.log" || true ) &
  fi

  echo "{\"t\":\"$(date -u +%FT%TZ)\",\"iter\":$IT}" > /opt/TRAIN_DONE
  aws s3 cp /opt/TRAIN_DONE "s3://$S3_BUCKET/$ITER_PREFIX/TRAIN_DONE"
  echo "TRAIN DONE iter=$IT"
  done
  echo "waiting for overlapped duels"; wait
fi

sync_out
touch /opt/DRAINED && aws s3 cp /opt/DRAINED "s3://$S3_BUCKET/$S3_PREFIX/DRAINED"
aws s3 cp /root/run.log "s3://$S3_BUCKET/$S3_PREFIX/run.log" || true
DONE_OK=1
shutdown -h now
