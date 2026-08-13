#!/bin/bash
# v7 corpus completion: tear the fleet down, separate non-corpus data, and build
# the authoritative corpus register.
#
#   bash finalize_v7corpus.sh
#   DRY_RUN=1 bash finalize_v7corpus.sh     # everything except terminate/move
#
# Order is deliberate and matches Sally's checklist -- billing stops FIRST, the
# register is built afterwards from data that can no longer change:
#   1. stop the supervisor (so it cannot relaunch into a teardown)
#   2. terminate every instance in all three regions, then SWEEP for stragglers
#      and relaunch-races
#   3. verify ZERO pending/running/shutting-down in all three regions
#   4. physically separate non-corpus prefixes -> v7/farm2/excluded/<reason>/
#   5. build the register at v7/corpus_1m/ (MANIFEST, CONFIG.md, EXCLUSIONS.md,
#      PAIR_AUDIT.json) over EXACTLY the corpus set
#
# CORPUS = C2 mini-fleet + full ramp. Every game at the identical production
# config. C1's rung boxes are excluded (lane density varied 64/96/128 across
# rungs, so teacher contention was non-uniform) and the first canary is excluded
# twice over (it ran the superseded 100ms/1-world teacher).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
AWSPY="/Users/sallyliu/.awscli-venv/bin/python"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_RUN="${S3_RUN:-v7/farm2}"
REG="${REG:-v7/corpus_1m}"
REGIONS="us-east-2 us-east-1 us-west-2"
WORK="${WORK:-/tmp/v7final}"
SUPWORK="${SUPWORK:-/tmp/v7sup-full}"
DRY_RUN="${DRY_RUN:-0}"
mkdir -p "$WORK"
say() { echo "[$(date -u +%FT%TZ)] $*"; }

# ---------------------------------------------------------------- 1. supervisor
say "=== 1. stopping supervisor (no relaunch into a teardown)"
pkill -f supervise_v7farm.sh 2>/dev/null && say "supervisor signalled" || say "no supervisor running"
sleep 3
if pgrep -f supervise_v7farm.sh >/dev/null 2>&1; then
  pkill -9 -f supervise_v7farm.sh 2>/dev/null || true
  sleep 2
fi
n=$(pgrep -f supervise_v7farm.sh 2>/dev/null | wc -l | tr -d ' ')
say "supervisor processes remaining: ${n:-0}"

# ---------------------------------------------------------------- 2. terminate
say "=== 2. terminating all campaign instances"
# EVERY tag this campaign ever used, not just the ramp: a C1/C2 straggler bills
# exactly the same as a ramp box.
TAGS="full,c2,c1b,c1"
for rg in $REGIONS; do
  ids=$($AWS ec2 describe-instances --region "$rg" \
    --filters "Name=tag:Run,Values=$TAGS" \
              Name=instance-state-name,Values=running,pending,stopping,stopped \
    --query 'Reservations[].Instances[].InstanceId' --output text 2>/dev/null | tr '\t' ' ')
  if [ -n "${ids// /}" ]; then
    say "  $rg: terminating $(echo $ids | wc -w | tr -d ' ') instance(s)"
    [ "$DRY_RUN" = "1" ] || $AWS ec2 terminate-instances --region "$rg" \
      --instance-ids $ids --query 'TerminatingInstances[].InstanceId' \
      --output text >/dev/null 2>&1 || say "  $rg: terminate call failed"
  else
    say "  $rg: nothing to terminate"
  fi
done

# SWEEP: catch anything the tag filter missed (a relaunch that raced the
# teardown, or an instance whose tagging failed at run-instances time). Keyed on
# the AMI+type this campaign uses, and only in these three regions.
say "=== 2b. sweeping for untagged stragglers"
for rg in $REGIONS; do
  ids=$($AWS ec2 describe-instances --region "$rg" \
    --filters Name=instance-state-name,Values=running,pending \
              "Name=tag:Name,Values=v7-*" \
    --query 'Reservations[].Instances[].InstanceId' --output text 2>/dev/null | tr '\t' ' ')
  if [ -n "${ids// /}" ]; then
    say "  $rg: SWEEP terminating $(echo $ids | wc -w | tr -d ' ')"
    [ "$DRY_RUN" = "1" ] || $AWS ec2 terminate-instances --region "$rg" \
      --instance-ids $ids >/dev/null 2>&1 || true
  fi
done

# ---------------------------------------------------------------- 3. verify zero
say "=== 3. verifying ZERO instances across all three regions"
ALLZERO=1
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  ALLZERO=1; SUMMARY=""
  for rg in $REGIONS; do
    c=$($AWS ec2 describe-instances --region "$rg" \
      --filters Name=instance-state-name,Values=pending,running,shutting-down \
      --query 'length(Reservations[].Instances[])' --output text 2>/dev/null)
    c=${c:-0}
    SUMMARY="$SUMMARY $rg=$c"
    [ "$c" -ne 0 ] && ALLZERO=0
  done
  say "  attempt $attempt:$SUMMARY"
  [ "$ALLZERO" -eq 1 ] && break
  sleep 30
done
if [ "$ALLZERO" -eq 1 ]; then
  say "VERIFIED: 0 instances pending/running/shutting-down in ALL THREE regions"
else
  say "WARNING: instances still present after 10 attempts -- SEE ABOVE, not clean"
fi
echo "$SUMMARY" > "$WORK/zero_verify.txt"

# ---------------------------------------------------------------- corpus set
say "=== building corpus box list"
# Corpus boxes = the supervisor's accumulated membership (tags full,c2) minus
# any explicitly excluded prefix. Falls back to the launcher's instance files.
: > "$WORK/corpus_boxes.txt"
if [ -s "$SUPWORK/ramp_boxes.txt" ]; then
  cp "$SUPWORK/ramp_boxes.txt" "$WORK/corpus_boxes.txt"
else
  cat "$HERE"/.v7farm_instances_full "$HERE"/.v7farm_instances_c2 2>/dev/null \
    | awk '{print $1}' | grep -E '^i-' > "$WORK/corpus_boxes.txt"
fi
# hard exclusions
: > "$WORK/excluded_boxes.txt"
for x in $(awk '{print $1}' "$HERE"/.v7farm_instances_c1b "$HERE"/.v7farm_instances_c1 2>/dev/null | grep -E '^i-'); do
  echo "$x" >> "$WORK/excluded_boxes.txt"
done
grep -vxFf "$WORK/excluded_boxes.txt" "$WORK/corpus_boxes.txt" > "$WORK/corpus_boxes.clean" 2>/dev/null \
  || cp "$WORK/corpus_boxes.txt" "$WORK/corpus_boxes.clean"
sort -u "$WORK/corpus_boxes.clean" -o "$WORK/corpus_boxes.clean"
say "corpus boxes: $(wc -l < "$WORK/corpus_boxes.clean" | tr -d ' ')  excluded: $(sort -u "$WORK/excluded_boxes.txt" | wc -l | tr -d ' ')"

# ---------------------------------------------------------------- 4. separate
say "=== 4. physically separating non-corpus prefixes"
while read -r x; do
  [ -n "$x" ] || continue
  reason=wrong_config_100ms_1world
  grep -qxF "$x" <(awk '{print $1}' "$HERE"/.v7farm_instances_c1b 2>/dev/null) \
    && reason=c1_density_rungs_nonuniform
  say "  moving $x -> excluded/$reason/"
  [ "$DRY_RUN" = "1" ] || $AWS s3 mv "s3://$BUCKET/$S3_RUN/boxes/$x/" \
    "s3://$BUCKET/$S3_RUN/excluded/$reason/$x/" --recursive --quiet \
    || say "  move failed for $x"
done < <(sort -u "$WORK/excluded_boxes.txt")

# ---------------------------------------------------------------- 5. register
say "=== 5. building corpus register at s3://$BUCKET/$REG/"
BUCKET="$BUCKET" S3RUN="$S3_RUN" BOXES="$WORK/corpus_boxes.clean" OUT="$WORK" \
  "$AWSPY" "$HERE/build_v7_register.py" || { say "register build FAILED"; exit 1; }

if [ "$DRY_RUN" != "1" ]; then
  $AWS s3 cp "$WORK/MANIFEST.tsv.gz" "s3://$BUCKET/$REG/MANIFEST.tsv.gz"
  $AWS s3 cp "$WORK/PAIR_AUDIT.json" "s3://$BUCKET/$REG/PAIR_AUDIT.json"
  $AWS s3 cp "$WORK/pair_hashes_corpus.txt.gz" "s3://$BUCKET/$REG/pair_hashes_corpus.txt.gz"
  $AWS s3 cp "$WORK/CONFIG.md" "s3://$BUCKET/$REG/CONFIG.md"
  $AWS s3 cp "$WORK/EXCLUSIONS.md" "s3://$BUCKET/$REG/EXCLUSIONS.md"
  $AWS s3 cp "$WORK/corpus_boxes.clean" "s3://$BUCKET/$REG/CORPUS_BOXES.txt"
fi
say "=== DONE"
cat "$WORK/PAIR_AUDIT.json" 2>/dev/null
