#!/bin/bash
# Gate training on harvest DATA QUALITY, not just on harvest finishing.
#
# The canary only proves the pipeline runs; it cannot see that games were
# silently merged. `rows_unresolved` counts rows that fell back to the raw
# battle TAG because their game id was missing from `known` -- and tags reset
# whenever a local server restarts, so a fallback row can be filed under a
# DIFFERENT game and inherit the wrong winner. One box harvested at 187
# rows/game where a clean box gives 72, which is what this measures.
#
# If the corpus-wide fallback rate exceeds THRESH, write ABLATION_CANARY_FAILED
# so launch_training.sh refuses to spend three big boxes on corrupt labels.
set -uo pipefail
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="pokebot-valuenet-389825051723"
S3AB="truestate/ablation1"
BOXES="${BOXES:-65}"
THRESH="${THRESH:-2}"          # percent of rows allowed to fall back
OUT="${OUT:-/Users/sallyliu/pokemon-fast-bot/truestate/farm/cloud/harvest_quality.json}"

log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
log "watchdog up: gating training at >${THRESH}% unresolved rows"

while true; do
  n=$($AWS s3 ls "s3://$BUCKET/$S3AB/stats/" 2>/dev/null | wc -l | tr -d ' ')
  if [ "${n:-0}" -eq 0 ]; then sleep 60; continue; fi

  rm -rf /tmp/hq && mkdir -p /tmp/hq
  $AWS s3 sync "s3://$BUCKET/$S3AB/stats/" /tmp/hq/ --quiet 2>/dev/null
  python3 - "$OUT" "$THRESH" "$n" "$BOXES" <<'PY'
import glob, json, sys
out, thresh, n, boxes = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tot = {"games": 0, "rows": 0, "rows_unresolved": 0, "rows_by_parent": 0,
       "winners_recovered_from_logs": 0, "games_missing_winner": 0,
       "duplicate_pairs": 0, "boxes": 0}
worst = []
for f in sorted(glob.glob("/tmp/hq/*.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    tot["boxes"] += 1
    for k in tot:
        if k != "boxes":
            tot[k] += d.get(k, 0) or 0
    rpg = d.get("rows_per_game", 0)
    if rpg > 120:                      # clean boxes sit near 72
        worst.append((f.split("/")[-1], rpg, d.get("rows_unresolved", 0)))
pct = 100.0 * tot["rows_unresolved"] / max(1, tot["rows"])
tot["pct_unresolved"] = round(pct, 3)
tot["rows_per_game"] = round(tot["rows"] / max(1, tot["games"]), 2)
tot["suspicious_boxes"] = sorted(worst, key=lambda x: -x[1])[:8]
tot["progress"] = f"{n}/{boxes}"
json.dump(tot, open(out, "w"), indent=1)
print(json.dumps({k: tot[k] for k in
      ("boxes", "games", "rows", "rows_per_game", "pct_unresolved",
       "winners_recovered_from_logs", "games_missing_winner", "duplicate_pairs")}))
PY

  if [ "${n:-0}" -ge "$BOXES" ]; then
    pct=$(python3 -c "import json;print(json.load(open('$OUT'))['pct_unresolved'])")
    bad=$(python3 -c "print(1 if $pct > $THRESH else 0)")
    if [ "$bad" = "1" ]; then
      log "FAIL: ${pct}% of rows unresolved (> ${THRESH}%) — blocking training"
      echo "harvest quality gate failed: ${pct}% unresolved rows" > /tmp/qfail.txt
      $AWS s3 cp /tmp/qfail.txt "s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED" --quiet
    else
      log "PASS: ${pct}% unresolved — harvest quality OK"
    fi
    log "final: $(cat $OUT | tr -d '\n' | head -c 400)"
    break
  fi
  sleep 60
done
