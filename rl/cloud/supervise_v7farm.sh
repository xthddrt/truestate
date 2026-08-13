#!/bin/bash
# v7 farm supervisor: fleet progress, stall alarm, relaunch, run-wide pair gate.
#
#   RUN_TAG=full BOXES_USE2=31 BOXES_USE1=18 BOXES_USW2=16 \
#     TARGET=1000000 GAMES_PER_BOX=15385 nohup bash supervise_v7farm.sh > sup.log 2>&1 &
#
# Two things here cannot be done on a box and so have to live centrally:
#
#   1. RUN-WIDE TEAM-PAIR UNIQUENESS. Each box audits its OWN games, but no box
#      can see another box's teams, so a pair repeated ACROSS boxes is invisible
#      to all of them. This accumulates every box's uploaded hashes into one set
#      and, on any cross-box collision, writes the run-wide HALT that drains the
#      entire fleet -- a collision at randbats' team-space size is a PRNG seeding
#      defect, not chance, and every game after it is suspect.
#   2. RELAUNCH. A reclaimed box cannot restart itself.
#
# Progress is read from each box's heartbeat.jsonl -- ONE GET per box. The
# bucket is never recursively listed: it holds millions of objects and farm1's
# recursive scans took >5 min and got slower every time.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
# The awscli venv ships botocore (not boto3). ONE python process doing threaded
# GETs replaces 65 `aws s3 cp` invocations whose ~1.5s CLI startup each put a
# single poll at 20-35s -- arithmetically incompatible with 30s reclaim healing.
AWSPY="/Users/sallyliu/.awscli-venv/bin/python"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_RUN="${S3_RUN:-v7/farm2}"
RUN_TAG="${RUN_TAG:-full}"
# CORPUS MEMBERSHIP (Sally): the 1M corpus is every game played at the identical
# production config -- C2's mini-fleet plus the ramp. C1's rung boxes are NOT
# corpus: their lane density varied 64/96/128 across rungs, so teacher contention
# was non-uniform, and it is cleaner to drop ~15k games than to ship a corpus
# with an asterisk. The wrong-config 100ms/1-world canary is excluded twice over
# (not in these tags, and named in EXCLUDE_BOXES).
# This is what makes TARGET mean "corpus games", not "ramp games": counting the
# ramp alone would overshoot to ~1.047M and leave C2's 47,557 games uncounted.
CORPUS_TAGS="${CORPUS_TAGS:-full,c2}"
TARGET="${TARGET:-1000000}"
POLL="${POLL:-30}"
STALL_S="${STALL_S:-180}"
# Heartbeat freshness cutoff. This was USED in the aggregation but never
# DECLARED, and `set -u` killed the supervisor 4 minutes into the full ramp --
# after which nothing relaunched reclaimed boxes and nothing counted toward the
# million for over an hour. Every variable this script reads is now either
# declared here or ${:-}-guarded at its use site.
STALE_S="${STALE_S:-240}"
MAX_RELAUNCH="${MAX_RELAUNCH:-40}"
BOXES_USE2="${BOXES_USE2:-0}"; BOXES_USE1="${BOXES_USE1:-0}"; BOXES_USW2="${BOXES_USW2:-0}"

WORK="${WORK:-/tmp/v7sup-$RUN_TAG}"
mkdir -p "$WORK/pairs" "$WORK/hb" "$WORK/hwm"
ALLHASH="$WORK/pair_hashes_all.txt"; : > "$ALLHASH"
PULLED="$WORK/pulled.txt"; : > "$PULLED"
# Accumulated ramp membership (instance ids seen under tag Run=$RUN_TAG).
MEMBERS="$WORK/ramp_boxes.txt"; : >> "$MEMBERS"
: >> "$WORK/anom_seen.txt"
: > "$WORK/anomalies.txt"
npairs=0; nuniq=0; live=0; stale=0; completed=0; total=0; fails=0; nbox=0
RUNNING_IDS=""; NEAR_END=0

cat > "$WORK/agg.py" <<'PYEOF'
import concurrent.futures as cf, datetime, json, os, sys
from botocore.session import get_session
from botocore.config import Config

boxes_file = sys.argv[1]
bucket, s3run = os.environ["BUCKET"], os.environ["S3RUN"]
hwm, stale_s = os.environ["HWM"], int(os.environ["STALE_S"])
running = set(os.environ.get("RUNNING", "").split())
gpb = int(os.environ["GPB"])
boxes = [x.strip() for x in open(boxes_file) if x.strip()]

cfg = Config(retries={"max_attempts": 2, "mode": "standard"},
             max_pool_connections=40, connect_timeout=5, read_timeout=10)
sess = get_session()
try:
    loc = sess.create_client("s3", region_name="us-east-1").get_bucket_location(
        Bucket=bucket)["LocationConstraint"] or "us-east-1"
except Exception:
    loc = "us-east-1"
client = sess.create_client("s3", region_name=loc, config=cfg)


def fetch(b):
    try:
        body = client.get_object(
            Bucket=bucket,
            Key="%s/boxes/%sheartbeat.jsonl" % (s3run, b))["Body"].read()
    except Exception:
        return b, None
    last = None
    for line in body.decode("utf-8", "replace").splitlines():
        if line.strip():
            last = line
    return b, last


now = datetime.datetime.now(datetime.timezone.utc)
live = stale = completed = 0
anoms = []
with cf.ThreadPoolExecutor(max_workers=24) as ex:
    results = list(ex.map(fetch, boxes))
for b, last in results:
    iid = b.rstrip("/").split("/")[-1]
    if not last:
        continue
    try:
        d = json.loads(last)
    except Exception:
        continue
    g, f = d.get("games") or 0, d.get("failures") or 0
    p = os.path.join(hwm, iid)
    try:
        pg, pf = json.load(open(p))
    except Exception:
        pg = pf = 0
    # ANOMALY: a box's game counter is cumulative and can only rise. A fall means
    # a counter bug, not slow progress, and would corrupt the authoritative total.
    if g < pg:
        anoms.append((iid, "games counter DECREASED %d -> %d" % (pg, g)))
    if g >= pg or f >= pf:
        json.dump([max(g, pg), max(f, pf)], open(p, "w"))
    if f + g > 200 and f / float(f + g) > 0.02:
        anoms.append((iid, "failure rate %.2f%% (%d/%d) over 2%%" % (
            100.0 * f / (f + g), f, f + g)))
    try:
        age = (now - datetime.datetime.fromisoformat(
            d["t"].replace("Z", "+00:00"))).total_seconds()
    except Exception:
        age = 1e9
    if age <= stale_s:
        live += 1
    else:
        stale += 1
        # wedged = quiet heartbeat while EC2 still says running. Threshold 900s, NOT
        # 180s: at load ~210 the box's own 30s heartbeat uploader is starved by the
        # lanes and by the 4500-object batch sync, so a HEALTHY box goes quiet for
        # minutes. Verified on i-098a6d5ae9c2f5ef9: 1189s "wedged" while its run.log
        # showed batch 0 finishing 1504 games, 0 failures, clean pair audit.
        # A terminated box
        # going quiet is normal and must not alarm.
        if iid in running and age > 900:
            # A stale heartbeat is NOT evidence of a wedge. At load ~210 the
            # box's own 30s uploader is starved by 96 lanes and the 4500-object
            # batch sync, so a HEALTHY box goes quiet for a long time -- proven
            # on i-098a6d5ae9c2f5ef9, which was flagged while its run.log showed
            # batches 0-5 completing (9,024 games, 0 duplicate pairs).
            # sync_out refreshes run.log every 60s from a DIFFERENT code path, so
            # it is an independent liveness probe. Only when BOTH channels are
            # silent is the box actually wedged. This costs one HEAD per stale
            # box (a handful), not per box.
            try:
                h = client.head_object(
                    Bucket=bucket, Key="%s/boxes/%s/run.log" % (s3run, iid))
                rl_age = (now - h["LastModified"]).total_seconds()
            except Exception:
                rl_age = 1e9
            if rl_age > 900:
                anoms.append((iid,
                              "WEDGED: heartbeat %ds AND run.log %ds stale, instance running"
                              % (int(age), int(rl_age))))
    if max(g, pg) >= gpb and iid not in running:
        completed += 1
tg = tf = 0
for name in os.listdir(hwm):
    try:
        g, f = json.load(open(os.path.join(hwm, name)))
        tg += g
        tf += f
    except Exception:
        pass
with open(os.environ["ANOM"], "w") as fh:
    for iid, why in anoms:
        fh.write("%s\t%s\n" % (iid, why))
print(tg, tf, live, stale, completed)
PYEOF
RELAUNCHED=0
LAST_TOTAL=0
LAST_PROGRESS=$(date +%s)
STALL_FIRED=0

say() { echo "[$(date -u +%FT%TZ)] $*"; }

region_boxes() { case "$1" in
  us-east-1) echo "$BOXES_USE1" ;; us-east-2) echo "$BOXES_USE2" ;;
  us-west-2) echo "$BOXES_USW2" ;; esac; }

running_in() {  # $1=region -> count of live instances for this run
  $AWS ec2 describe-instances --region "$1" \
    --filters "Name=tag:Run,Values=$RUN_TAG" \
              Name=instance-state-name,Values=running,pending \
    --query 'length(Reservations[].Instances[])' --output text 2>/dev/null || echo 0
}

say "supervisor up: run=$RUN_TAG target=$TARGET boxes use2=$BOXES_USE2 use1=$BOXES_USE1 usw2=$BOXES_USW2"

while true; do
  # EXCLUDE_BOXES: prefixes whose games must NOT count toward the target. The
  # first canary ran the superseded 100ms/1-world teacher before Sally changed
  # the config to 50ms/2-worlds; its 1,283 games are real games of the WRONG
  # teacher and would both inflate the count and contaminate training if
  # harvested. Its prefix also carries a WRONG_CONFIG_DO_NOT_HARVEST marker.
  # RAMP MEMBERSHIP, from EC2 tags -- not from the S3 prefix. The prefix
  # accumulates every box that ever ran (C1's rung box, C2's mini-fleet, the
  # wrong-config canary), so listing it reported 74 "boxes" for a 65-box fleet
  # and blended three different experiments into one counter. The tag
  # Run=$RUN_TAG is authoritative, and accumulating it across polls means a
  # reclaimed box keeps counting (its games are in S3 and are real) while
  # relaunched boxes join automatically with no bookkeeping in the launcher.
  # ONE describe per region per cycle, reused for membership, per-region running
  # counts and the wedged-vs-terminated anomaly test. At a 30s relaunch cadence
  # a second round of describes would double the API load for no new information.
  for rg in us-east-2 us-east-1 us-west-2; do
    $AWS ec2 describe-instances --region "$rg" \
      --filters "Name=tag:Run,Values=$CORPUS_TAGS" \
      --query 'Reservations[].Instances[].[InstanceId,State.Name]' \
      --output text 2>/dev/null > "$WORK/inst_$rg.txt" || : > "$WORK/inst_$rg.txt"
    awk '{print $1}' "$WORK/inst_$rg.txt" | grep -E '^i-' >> "$MEMBERS" || true
  done
  RUNNING_IDS=$(cat "$WORK"/inst_*.txt 2>/dev/null \
    | awk '$2=="running"||$2=="pending"{print $1}' | tr '\n' ' ')
  sort -u "$MEMBERS" -o "$MEMBERS" 2>/dev/null || true
  boxes=$($AWS s3 ls "s3://$BUCKET/$S3_RUN/boxes/" 2>/dev/null | awk '/PRE/{print $2}' \
    | while read -r b; do grep -qxF "${b%/}" "$MEMBERS" 2>/dev/null && echo "$b"; done)
  if [ -n "${EXCLUDE_BOXES:-}" ]; then
    for x in $EXCLUDE_BOXES; do
      boxes=$(echo "$boxes" | grep -v "$x" || true)
    done
  fi
  # PARALLEL heartbeat fetch. Sequentially, 65 boxes x ~0.5s put a cycle at
  # 40-60s, which makes the promised <=30s reclaim-healing cadence arithmetically
  # impossible -- the loop cannot react faster than it can observe. 24-way
  # parallel puts a cycle back under ~5s.
  nbox=$(printf '%s\n' $boxes | grep -c . 2>/dev/null || true); nbox=${nbox:-0}
  printf '%s\n' $boxes | grep . > "$WORK/boxes.txt" || : > "$WORK/boxes.txt"
  # HIGH-WATER MARKS, not a live sum. A box's own game counter is monotonic, but
  # a transient S3 fetch failure drops that box out of a naive sum and makes the
  # FLEET total go backwards -- observed in the dry run (4,736 -> 1,283 when one
  # of two heartbeats failed to fetch). A total that can decrease breaks both
  # things that depend on it: the stall alarm (no apparent progress => false
  # incident) and the 1M target check. Persisting a per-box maximum makes the
  # fleet total monotonic and immune to fetch failures, and it also keeps games
  # from boxes that have since died -- those games are real and are in S3.
  # `live` is counted separately from FRESH heartbeats only.
  # Aggregation runs from a FILE, not an inline heredoc: a heredoc inside a
  # process substitution -- read < <(python3 - <<'EOF' ... EOF) -- is a bash
  # parse error ("no closing `)'") and killed the supervisor on its very first
  # cycle. Writing it once at startup also avoids re-parsing it every 30s.
  read -r total fails live stale completed < <(
    STALE_S="$STALE_S" HWM="$WORK/hwm" RUNNING="$RUNNING_IDS" \
    GPB="${GAMES_PER_BOX:-20000}" ANOM="$WORK/anomalies.txt" \
    BUCKET="$BUCKET" S3RUN="$S3_RUN" \
    "$AWSPY" "$WORK/agg.py" "$WORK/boxes.txt"
  ) || { total=$LAST_TOTAL; fails=0; live=0; stale=0; completed=0; }

  # publish anomalies once each, so the watchdog can diagnose without ssh
  if [ -s "$WORK/anomalies.txt" ]; then
    while IFS=$'\t' read -r aid why; do
      [ -n "${aid:-}" ] || continue
      grep -qxF "$aid|$why" "$WORK/anom_seen.txt" 2>/dev/null && continue
      say "ANOMALY $aid: $why"
      printf '{"box":"%s","reason":"%s","t":"%s"}\n' "$aid" "$why" "$(date -u +%FT%TZ)" \
        > "$WORK/anom.json"
      $AWS s3 cp "$WORK/anom.json" "s3://$BUCKET/$S3_RUN/anomalies/ANOMALY_$aid" --quiet || true
      echo "$aid|$why" >> "$WORK/anom_seen.txt"
    done < "$WORK/anomalies.txt"
  fi

  # ---- run-wide team-pair gate: pull each box's new pair-hash files once.
  # Every 4th cycle (~2 min), not every cycle: a cross-box pair collision does
  # not need 30s detection latency, and this is 2 API calls per box per pass --
  # at 30s it would dominate the loop and slow the thing that DOES need 30s
  # latency (reclaim healing).
  # Cycle 4, 8, 12... -- deliberately NOT cycle 1: the first cycle must bring
  # supervision (counter + reclaim healing) online immediately rather than
  # spending its first minutes pulling pair hashes.
  CYCLE=$((${CYCLE:-0} + 1))
  if [ $((CYCLE % 4)) -eq 0 ]; then
  # Parallel, and idempotent by FILE EXISTENCE rather than an appended ledger:
  # 24 concurrent writers appending to one $PULLED file race and lose entries.
  export SUP_PAIRS="$WORK/pairs"
  printf '%s\n' $boxes | grep . | xargs -P 24 -n1 sh -c '
    b="$1"
    for k in $("$SUP_AWS" s3 ls "s3://$SUP_BUCKET/$SUP_S3RUN/boxes/${b}pairs/" 2>/dev/null | sed "s/.* //"); do
      [ -n "$k" ] || continue
      n=$(printf "%s%s" "$b" "$k" | tr "/" "_")
      [ -f "$SUP_PAIRS/$n" ] && continue
      "$SUP_AWS" s3 cp "s3://$SUP_BUCKET/$SUP_S3RUN/boxes/${b}pairs/$k" \
        "$SUP_PAIRS/$n" --quiet 2>/dev/null || true
    done
  ' sh 2>/dev/null || true
  if ls "$WORK"/pairs/* >/dev/null 2>&1; then
    cat "$WORK"/pairs/* > "$ALLHASH" 2>/dev/null
    npairs=$(wc -l < "$ALLHASH" | tr -d ' ')
    nuniq=$(cut -f1 "$ALLHASH" | sort -u | wc -l | tr -d ' ')
    dups=$((npairs - nuniq))
    if [ "$dups" -gt 0 ] && [ ! -f "$WORK/HALTED" ]; then
      say "TEAM PAIR COLLISION RUN-WIDE: $dups duplicate pair(s) over $npairs games"
      cut -f1 "$ALLHASH" | sort | uniq -d | head -5 | while read -r h; do
        say "  colliding hash $h in: $(grep -l "$h" "$WORK"/pairs/* | head -3 | tr '\n' ' ')"
      done
      printf '{"run":"%s","duplicate_pairs":%s,"pairs":%s,"t":"%s"}\n' \
        "$RUN_TAG" "$dups" "$npairs" "$(date -u +%FT%TZ)" > "$WORK/PAIR_COLLISION"
      $AWS s3 cp "$WORK/PAIR_COLLISION" "s3://$BUCKET/$S3_RUN/PAIR_COLLISION"
      $AWS s3 cp "$ALLHASH" "s3://$BUCKET/$S3_RUN/pair_hashes_all.txt" --quiet
      # HALT the whole fleet: every box checks this once per batch
      echo "pair collision" > "$WORK/HALT"
      $AWS s3 cp "$WORK/HALT" "s3://$BUCKET/$S3_RUN/HALT"
      touch "$WORK/HALTED"
      say "HALT written -- fleet will drain. Investigate before resuming."
    fi
  fi
  fi   # end every-4th-cycle pair gate

  # ---- progress + stall alarm
  if [ "$total" -gt "$LAST_TOTAL" ]; then
    LAST_TOTAL="$total"; LAST_PROGRESS=$(date +%s); STALL_FIRED=0
  fi
  stalled=$(( $(date +%s) - LAST_PROGRESS ))
  rate=$(python3 -c "print(round($total/max(1,$live)))" 2>/dev/null || echo 0)
  say "boxes=$nbox live=$live${stale:+ stale=$stale} games=$total (~$rate/live box) failures=$fails pairs=${npairs:-0} uniq=${nuniq:-0} stalled=${stalled}s"
  if [ "$stalled" -gt "$STALL_S" ] && [ "$STALL_FIRED" -eq 0 ] && [ "$total" -gt 0 ]; then
    say "STALL ALARM: no fleet progress for ${stalled}s -- INCIDENT"
    STALL_FIRED=1
  fi

  if [ "$total" -ge "$TARGET" ]; then
    say "TARGET REACHED: $total >= $TARGET -- writing HALT to drain the fleet"
    echo "target reached" > "$WORK/HALT"
    $AWS s3 cp "$WORK/HALT" "s3://$BUCKET/$S3_RUN/HALT"
    $AWS s3 cp "$ALLHASH" "s3://$BUCKET/$S3_RUN/pair_hashes_all.txt" --quiet 2>/dev/null
    break
  fi

  # ---- relaunch deficits, IN THE BOX'S OWN REGION (quota is per region)
  # Skip healing in the last 5% -- boxes finishing near the target must not be
  # replaced by fresh boxes that boot for 6 minutes and then immediately drain.
  NEAR_END=$(python3 -c "print(1 if $total >= 0.95*$TARGET else 0)" 2>/dev/null || echo 0)
  if [ ! -f "$WORK/HALTED" ] && [ "$RELAUNCHED" -lt "$MAX_RELAUNCH" ] && [ "$NEAR_END" -eq 0 ]; then
    for rg in us-east-2 us-east-1 us-west-2; do
      want=$(region_boxes "$rg"); [ "${want:-0}" -gt 0 ] || continue
      # running NOW in this region, from the cycle's single describe
      have=$(awk '$2=="running"||$2=="pending"' "$WORK/inst_$rg.txt" 2>/dev/null | wc -l | tr -d ' ')
      have="${have:-0}"
      # boxes that finished their own quota are not a deficit to heal
      done_rg=$(awk '{print $1}' "$WORK/inst_$rg.txt" 2>/dev/null \
        | while read -r i; do
            g=$(python3 -c "import json;print(json.load(open('$WORK/hwm/'+[n for n in __import__('os').listdir('$WORK/hwm') if n.endswith('$i')][0]))[0])" 2>/dev/null || echo 0)
            [ "${g:-0}" -ge "${GAMES_PER_BOX:-20000}" ] && echo x
          done | wc -l | tr -d ' ')
      short=$((want - have - ${done_rg:-0}))
      if [ "$short" -gt 0 ]; then
        [ $((RELAUNCHED + short)) -gt "$MAX_RELAUNCH" ] && short=$((MAX_RELAUNCH - RELAUNCHED))
        [ "$short" -gt 0 ] || continue
        say "relaunching $short box(es) in $rg (have $have of $want, relaunched $RELAUNCHED/$MAX_RELAUNCH)"
        case "$rg" in
          us-east-2) B2=$short; B1=0; BW=0 ;;
          us-east-1) B2=0; B1=$short; BW=0 ;;
          us-west-2) B2=0; B1=0; BW=$short ;;
        esac
        # LANES_PER_VCPU and BATCH_GAMES MUST be forwarded: launch_v7farm.sh
        # defaults to 4 lanes/vCPU (=64 lanes), so a relaunched box would
        # silently rejoin the fleet at the WRONG density -- 64 lanes measured
        # 6,969 games/hr vs 96 lanes' 7,695, i.e. every replacement box would
        # quietly run 10% slow for the rest of the campaign.
        MODE=v7farm SKIP_PACK=1 RUN_TAG="$RUN_TAG" \
          BOXES_USE2=$B2 BOXES_USE1=$B1 BOXES_USW2=$BW \
          LANES_PER_VCPU="${LANES_PER_VCPU:-6}" \
          BATCH_GAMES="${BATCH_GAMES:-1500}" \
          GAMES_PER_BOX="${GAMES_PER_BOX:-20000}" \
          bash "$HERE/launch_v7farm.sh" >> "$WORK/relaunch.log" 2>&1 \
          && RELAUNCHED=$((RELAUNCHED + short)) \
          || say "relaunch in $rg FAILED (see $WORK/relaunch.log)"
      fi
    done
  fi

  sleep "$POLL"
done
say "supervisor done: $LAST_TOTAL games"
