"""Build the v7 1M-game corpus register.

Produces, over EXACTLY the corpus box set:
  MANIFEST.tsv.gz          one row per game: box, key, game_id, config fingerprint
  PAIR_AUDIT.json          total pairs, unique pairs, collisions (must be 0)
  pair_hashes_corpus.txt   every game's (p1,p2) species-pair hash
  CONFIG.md / EXCLUSIONS.md

Listing is PER BOX and parallel. The bucket holds millions of objects and a
recursive scan of the whole prefix took >5 min on farm1 and got slower every
run, so the whole register is built from per-box paginated LISTs instead.

env: BUCKET S3RUN BOXES OUT
"""
import concurrent.futures as cf
import gzip
import json
import os

from botocore.config import Config
from botocore.session import get_session

BUCKET = os.environ["BUCKET"]
S3RUN = os.environ["S3RUN"]
BOXES = os.environ["BOXES"]
OUT = os.environ["OUT"]

# The teacher fingerprint. Every corpus game was produced under exactly this
# configuration; it is recorded per row so a future consumer can verify corpus
# homogeneity without trusting the directory it found the file in.
FINGERPRINT = "v6ref_nopuct+sidecar/50ms/2worlds/1wave/argmax/tera0.001-0.3333/96lanes"

cfg = Config(retries={"max_attempts": 5, "mode": "standard"},
             max_pool_connections=64, connect_timeout=5, read_timeout=30)
sess = get_session()
try:
    loc = sess.create_client("s3", region_name="us-east-1").get_bucket_location(
        Bucket=BUCKET)["LocationConstraint"] or "us-east-1"
except Exception:
    loc = "us-east-1"
client = sess.create_client("s3", region_name=loc, config=cfg)

boxes = [b.strip().rstrip("/") for b in open(BOXES) if b.strip()]

# Independent per-box expected teams.json counts (one file per box, numeric
# lines that sum to the count). A truncated LIST is indistinguishable from a
# small box without this: the 01:06 build silently kept partial pages on every
# box and produced a 363k-game manifest over a 1.03M-game corpus.
EXPECTED_DIR = os.environ.get("EXPECTED_DIR")
EXPECTED = {}
if EXPECTED_DIR:
    for _b in boxes:
        _p = os.path.join(EXPECTED_DIR, _b)
        if os.path.exists(_p):
            EXPECTED[_b] = sum(int(l) for l in open(_p) if l.strip())
    print(f"expected counts loaded for {len(EXPECTED)}/{len(boxes)} boxes "
          f"(sum {sum(EXPECTED.values())})")


def list_box(box):
    """-> (box, {game_id: artifacts}, [pair-hash keys])

    COMPLETENESS. A game is corpus-eligible only if every artifact a consumer
    needs survived: the teams.json answer key, BOTH sides' protocol logs (the
    conformance sweep replays them), and at least one rows file (the training
    data itself). A box terminated mid-batch can leave a game dir with some of
    these and not others -- a teams.json whose logs never synced is a hole that
    would surface much later as a harvest error, so it is filtered here instead.

    Each attempt restarts this box's listing from scratch (partial pages must
    never survive into the result), and the attempt only counts if the number
    of teams.json seen equals the box's independently counted expectation.
    Exhausting attempts raises: a short register must never be written silently.

    IDENTITY. Game filename stems are NOT unique: the stamp is per BATCH and
    lane/seq restart per GROUP server, so <stamp>-l6-000006 legitimately exists
    once in each of the 16 g-dirs of a batch. art{} is therefore keyed by the
    full path base (out/b<NNN>/g<k>/<stem>) -- keying by stem collapses ~2.9
    real games into one entry (the 363k-manifest bug).
    """
    expected = EXPECTED.get(box)
    last = None
    for attempt in range(1, 6):
        art, pairs = {}, []
        err = None
        paginator = client.get_paginator("list_objects_v2")
        try:
            for page in paginator.paginate(Bucket=BUCKET,
                                           Prefix=f"{S3RUN}/boxes/{box}/out/"):
                for o in page.get("Contents", []):
                    k = o["Key"]
                    if "/rows/" in k:
                        # .../g<k>/rows/<game_id>/p1/<battletag>_p1.rows.jsonl
                        gid = k.split("/rows/", 1)[1].split("/", 1)[0]
                        if gid:
                            base = k.split("/rows/", 1)[0] + "/" + gid
                            a = art.setdefault(base, {})
                            a["rows"] = a.get("rows", 0) + 1
                        continue
                    name = k.rsplit("/", 1)[-1]
                    if name.endswith(".teams.json"):
                        art.setdefault(k[: -len(".teams.json")], {})["teams"] = k
                    elif name.endswith(".p1.log.gz"):
                        art.setdefault(k[: -len(".p1.log.gz")], {})["p1"] = 1
                    elif name.endswith(".p2.log.gz"):
                        art.setdefault(k[: -len(".p2.log.gz")], {})["p2"] = 1
            for page in paginator.paginate(Bucket=BUCKET,
                                           Prefix=f"{S3RUN}/boxes/{box}/pairs/"):
                for o in page.get("Contents", []):
                    pairs.append(o["Key"])
        except Exception as e:
            err = e
        # >= not ==: the expected counts are a snapshot taken while the last
        # relaunched boxes were still syncing, so a box may legitimately hold
        # MORE games than expected. Fewer is the truncation failure mode.
        teams_seen = sum(1 for a in art.values() if a.get("teams"))
        if err is None and (expected is None or teams_seen >= expected):
            return box, art, pairs
        last = f"teams_seen={teams_seen} expected={expected} err={err}"
        print(f"[retry] {box} attempt {attempt}/5: {last}", flush=True)
    raise RuntimeError(f"box {box}: listing failed verification after 5 attempts ({last})")


print(f"listing {len(boxes)} corpus boxes in parallel...")
results = []
with cf.ThreadPoolExecutor(max_workers=24) as ex:
    for i, r in enumerate(ex.map(list_box, boxes), 1):
        results.append(r)
        if i % 10 == 0:
            print(f"  {i}/{len(boxes)} boxes listed")

def complete(a):
    return bool(a.get("teams")) and a.get("p1") and a.get("p2") and a.get("rows")


total_games = 0
incomplete_by_box = {}
deficiency = {"no_teams": 0, "no_p1": 0, "no_p2": 0, "no_rows": 0}
man_path = os.path.join(OUT, "MANIFEST.tsv.gz")
inc_path = os.path.join(OUT, "INCOMPLETE.tsv")
with gzip.open(man_path, "wt") as fh, open(inc_path, "w") as ifh:
    fh.write("box\tkey\tgame_id\tteacher_config\n")
    ifh.write("box\tgame_id\tmissing\n")
    for box, art, _ in results:
        inc = 0
        for base, a in sorted(art.items()):
            # game_id column = path under out/ (b<NNN>/g<k>/<stem>): the stem
            # alone is ambiguous, the relpath is the game's unique identity.
            rel = base.split("/out/", 1)[1]
            if complete(a):
                fh.write(f"{box}\t{a['teams']}\t{rel}\t{FINGERPRINT}\n")
                total_games += 1
            else:
                inc += 1
                miss = []
                if not a.get("teams"):
                    miss.append("teams"); deficiency["no_teams"] += 1
                if not a.get("p1"):
                    miss.append("p1"); deficiency["no_p1"] += 1
                if not a.get("p2"):
                    miss.append("p2"); deficiency["no_p2"] += 1
                if not a.get("rows"):
                    miss.append("rows"); deficiency["no_rows"] += 1
                ifh.write(f"{box}\t{rel}\t{','.join(miss)}\n")
        incomplete_by_box[box] = inc
print(f"MANIFEST: {total_games} complete games")
print(f"incomplete (excluded from MANIFEST): {sum(incomplete_by_box.values())}")
print(f"deficiency breakdown: {deficiency}")

# Per-box classification for boxes that carried a WEDGED/ANOMALY marker. The
# markers fired during the final termination wave, when a box being shut down
# stops refreshing BOTH heartbeat and run.log -- indistinguishable from a real
# wedge at the moment of the poll. Completeness is the evidence that settles it.
FLAGGED = [b.strip() for b in os.environ.get("FLAGGED_BOXES", "").split(",") if b.strip()]
flagged_report = {}
for box, art, _ in results:
    if box in FLAGGED:
        tot = len(art)
        good = sum(1 for a in art.values() if complete(a))
        flagged_report[box] = {"games_seen": tot, "complete": good,
                               "incomplete": tot - good}
json.dump(flagged_report, open(os.path.join(OUT, "FLAGGED_BOXES.json"), "w"), indent=1)
print(f"flagged-box report: {json.dumps(flagged_report)}")

# ---- pair audit over EXACTLY the corpus set
#
# COVERAGE IS PER (box, batch), never per game name: pair-file lines carry the
# ambiguous filename stem, so the only sound unit of attestation is the batch.
# A batch's pair file (written at batch close) is accepted iff it has at least
# as many entries as the batch has teams.json games; a missing or SHORT file
# (box killed mid-drain) voids the whole batch, whose games are then re-hashed
# from their teams.json directly -- file entries for a voided batch are
# discarded so no game is counted twice.
print("fetching per-batch pair hashes...")

games_by_batch = {}  # (box, bNNN) -> [(teams_key, relpath)] for games WITH teams
for box, art, _ in results:
    for base, a in art.items():
        if a.get("teams"):
            rel = base.split("/out/", 1)[1]
            games_by_batch.setdefault((box, rel.split("/", 1)[0]), []).append(
                (a["teams"], rel))

pair_keys = [(box, k) for box, _, pairs in results for k in pairs]


def get_pairs(bk):
    box, k = bk
    batch = k.rsplit("/", 1)[-1].replace("pair_hashes-", "").replace(".txt", "")
    try:
        body = client.get_object(Bucket=BUCKET, Key=k)["Body"].read()
    except Exception:
        return box, batch, None
    return box, batch, body.decode("utf-8", "replace")


entries_by_batch = {}
with cf.ThreadPoolExecutor(max_workers=24) as ex:
    for box, batch, text in ex.map(get_pairs, pair_keys):
        if text is None:
            continue
        ent = []
        for line in text.splitlines():
            parts = line.split("\t")
            if parts and parts[0].strip():
                ent.append((parts[0].strip(),
                            parts[1].strip() if len(parts) > 1 else "?"))
        entries_by_batch[(box, batch)] = ent

import hashlib  # noqa: E402

seen = {}
dups = []
npairs = 0
accepted_batches = voided_batches = surplus_entries = 0
refill = []  # (box, teams_key, relpath) for every game of every voided batch
hash_path = os.path.join(OUT, "pair_hashes_corpus.txt.gz")
with gzip.open(hash_path, "wt") as fh:
    for (box, batch), games in sorted(games_by_batch.items()):
        ent = entries_by_batch.get((box, batch))
        if ent is not None and len(ent) >= len(games):
            accepted_batches += 1
            surplus_entries += len(ent) - len(games)
            for h, gid in ent:
                npairs += 1
                fh.write(f"{h}\t{batch}/{gid}\t{box}\n")
                prev = seen.get(h)
                if prev is not None:
                    dups.append({"hash": h, "game_a": prev,
                                 "game_b": f"{box}/{batch}/{gid}"})
                else:
                    seen[h] = f"{box}/{batch}/{gid}"
        else:
            voided_batches += 1
            refill.extend((box, tk, rel) for tk, rel in games)
missing = refill
print(f"pair coverage: {accepted_batches} batches from pair files "
      f"(+{surplus_entries} surplus entries), {voided_batches} batches voided -> "
      f"{len(missing)} game(s) to hash from teams.json")


def species(t):
    if isinstance(t, dict):
        t = t.get("team") or t.get("pokemon") or []
    return sorted([m.get("species", "") for m in (t or [])
                   if isinstance(m, dict) and m.get("species")])


def hash_game(item):
    box, key, gid = item
    try:
        blob = json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception:
        return box, gid, None
    h = hashlib.sha1(json.dumps(
        [species(blob.get("p1")), species(blob.get("p2"))],
        sort_keys=True).encode()).hexdigest()
    return box, gid, h


filled = 0
if missing:
    with gzip.open(hash_path, "at") as fh, cf.ThreadPoolExecutor(max_workers=32) as ex:
        for i, (box, gid, h) in enumerate(ex.map(hash_game, missing), 1):
            if h is None:
                continue
            filled += 1
            npairs += 1
            fh.write(f"{h}\t{gid}\t{box}\n")
            prev = seen.get(h)
            if prev is not None:
                dups.append({"hash": h, "game_a": prev, "game_b": f"{box}/{gid}"})
            else:
                seen[h] = f"{box}/{gid}"
            if i % 5000 == 0:
                print(f"  gap-filled {i}/{len(missing)}")
print(f"pair gap filled: {filled}")

games_with_teams = sum(len(v) for v in games_by_batch.values())
audit = {
    "corpus_boxes": len(boxes),
    "games_in_manifest": total_games,
    "games_with_teams_json": games_with_teams,
    "team_pairs": npairs,
    "unique_pairs": len(seen),
    "duplicate_pairs": len(dups),
    "examples": dups[:5],
    "teacher_config": FINGERPRINT,
    "batches_accepted_from_pair_files": accepted_batches,
    "batches_voided_and_rehashed": voided_batches,
    "surplus_pair_entries": surplus_entries,
    "pairs_from_batch_files": npairs - filled,
    "pairs_rehashed_from_teams_json": filled,
    # every game with a teams.json must carry exactly one pair hash for the
    # guarantee to mean anything (surplus entries attest games whose artifacts
    # did not survive; they only strengthen the no-repeat check).
    "pairs_cover_all_games": npairs - surplus_entries == games_with_teams,
}
json.dump(audit, open(os.path.join(OUT, "PAIR_AUDIT.json"), "w"), indent=1)
print(json.dumps(audit, indent=1))

with open(os.path.join(OUT, "CONFIG.md"), "w") as fh:
    fh.write(f"""# v7 teacher corpus -- exact configuration

Every game in this corpus was produced under one configuration. Any file not
listed in `MANIFEST.tsv.gz` is NOT part of the corpus, regardless of where it
sits in the bucket.

| Thing | Value |
|---|---|
| Format | gen9randombattle |
| Teacher (both sides) | `valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin` |
| Constants sidecar | `valuenet_v6ref_nopuct.constants.json` (REQUIRED -- see below) |
| Search | `--search-time-ms 50 --search-parallelism 2 --search-pool-workers 2` |
| Worlds | 2, searched in ONE wave (`Budget: wall=50ms worlds=2 waves=1`) |
| Selection | `--selection-argmax-only --tera-gate-per-mon 0.001 --tera-gate-visit-frac 0.3333` |
| Logging | `--log-level DEBUG` (PS protocol frames present -> corpus is sweepable) |
| Density | 96 lanes/box (6 lanes/vCPU), 16 PS servers/box, m7a.4xlarge |
| Fingerprint | `{FINGERPRINT}` |

## Value targets

Each decision logs `RootValuePooled: <v> worlds=<n> chance_sum=<c>` exactly ONCE
-- the sample_chance-weighted mean of the per-world root values, i.e. the same
weighting the policy is pooled under. Per-world diagnostics are logged as
`RootValueWorld <i>:` and MUST NOT be used as targets.

`RootValuePooled` lines align 1:1 with emitted infostate rows, so the
decision <-> row join is positional. Verified on every preflight game.

## The sidecar is load-bearing

`foul-play/config.py` derives the constants path from the .bin. With the sidecar
absent the engine silently falls back to the CHAMPION's constants -- it does not
crash and does not warn. Confirm per game with:

    NN CONSTANTS: from valuenet_v6ref_nopuct.constants.json

## Layout

    boxes/<instance-id>/out/b<NNN>/g<k>/manifest.jsonl   one line per finished game
    boxes/<instance-id>/out/b<NNN>/g<k>/<gid>.p{{1,2}}.log.gz
    boxes/<instance-id>/out/b<NNN>/g<k>/<gid>.teams.json
    boxes/<instance-id>/out/b<NNN>/g<k>/rows/            per-decision infostate rows
    boxes/<instance-id>/pairs/pair_hashes-b<NNN>.txt

Read the corpus from `MANIFEST.tsv.gz`, never from a bare glob of `boxes/`.

**Filename stems are NOT unique.** `<gid>` = `<stamp>-l<lane>-<seq>` where the
stamp is per BATCH and lane/seq restart per GROUP server: `...T063239-l6-000006`
exists once in EACH of a batch's 16 g-dirs, as 16 different games. A game's
identity is its full path (`MANIFEST.tsv.gz`'s `game_id` column is the path
under `out/`). Every downstream join -- reveal-mask derivation, preprocessing,
conformance sweeps -- must key on the path, never on the bare stem.

## Incident: batch-boundary server death (2026-08-12 ~06:26Z)

**Data impact: ZERO.** A failed attempt produces no `teams.json`, no rows and no
pair hash, so failures cannot enter this register by construction -- the manifest
is built from `.teams.json` objects and the pair audit from the per-batch pair
files derived from them. The incident cost capacity, not data.

*What happened.* Fleet failures went 550 -> 2,707. Five boxes (the FASTEST ones,
i.e. those that had done the most batch-boundary server restarts) each showed
~580 `acceptor_never_ready` failures at ~1.7s/turns=0, concentrated in a SINGLE
server group per box (e.g. g6 on i-02f01ed666ca9089c, batch b009). A PS server
lost the port-rebind race when its group restarted at a batch boundary, so that
group's lanes had nothing to connect to while the other 15 groups ran normally.

*Why it did not cascade.* The >2% self-drain is evaluated per BATCH -- `ROOT` is
`$OUT/b<NNN>` and both counts come from that batch's `g*/manifest.jsonl` and
`g*/failures.jsonl` -- so it is a rolling ~1,500-game window, NOT cumulative. The
affected boxes sat at ~4% CUMULATIVE, which the drain never sees. No box wrote a
FAILRATE marker and none drained.

*Fix for future runs* (deliberately NOT applied mid-run -- the fleet was ~35 min
from target and the corpus was clean):

1. `start_servers()` must wait for the port to be free before binding (or set
   `SO_REUSEADDR`), instead of assuming `stop_servers()` + `sleep 3` released it.
   The race scales with restart count, which is why the fastest boxes hit it.
2. Per-group failure-streak recovery: N consecutive `acceptor_never_ready` in one
   group should restart THAT group's server rather than waiting for the next
   batch boundary. A whole group idling for a full batch is ~6% of a box.

## Incident: undercount -> phantom-deficit overshoot (2026-08-12 ~06:44-06:52Z)

**Data impact: ZERO** (extra games are ordinary corpus games). Cost impact: real.

*What happened.* The supervisor's live counter reads each box's `heartbeat.jsonl`.
Under load ~210 the heartbeat uploader is starved (see the wedge note below), so
the fleet total LAGGED the truth -- it read 916k when the corpus was already past
1,000,000. Simultaneously, boxes that finished their own 20,000-game quota
terminated, and terminated instances AGE OUT of `describe-instances` within about
an hour. The healer's deficit is `want - running - completed`, and an aged-out box
is counted in NEITHER term, so a finished box reads as a missing box. Both errors
push the same way: the healer saw `have 2 of 31`, and relaunched ~13 boxes into
the endgame taper to close a gap that did not exist.

*Why the overshoot is small.* The relaunched boxes had to boot (~6 min) before
producing, and the run was halted minutes later. Final corpus overshot the 1M
target by ~3.6%.

*Fixes for future runs:*

1. **Reconcile the counter against object counts periodically.** The heartbeat
   total is a steering signal, not truth; the authoritative number is the
   parallel per-box `teams.json` count (`count_corpus.py`, the same method that
   built this register). Reconcile every ~10 min and whenever a halt decision is
   near. A counter that can only lag must never be the sole halt trigger.
2. **Persist per-box completion.** Deficit accounting must treat "instance no
   longer known to EC2 AND its last high-water mark >= its quota" as COMPLETED,
   from a durable local record, not from an EC2 query that forgets.
3. **Disable healing during taper.** Below one box-boot's worth of remaining work,
   a relaunch can never repay its boot cost. The 95%-of-target guard existed but
   keyed off the LAGGING counter, so it never armed -- gate it on the reconciled
   count instead.

## Note: heartbeat staleness is not liveness

At 96 lanes the box's own 30s heartbeat uploader is starved by the lanes and by
the 4,500-object batch sync, so healthy boxes go quiet for over an hour. Verified
on `i-098a6d5ae9c2f5ef9`: flagged at 4,961s stale while its run.log showed
batches 0-5 completing (9,024 games, 0 duplicate pairs). `sync_out` refreshes
`run.log` every 60s from an independent code path, so a box is only genuinely
wedged when BOTH channels are silent. Nine boxes were flagged on the heartbeat
alone during this run; all nine were alive and producing.
""")

with open(os.path.join(OUT, "EXCLUSIONS.md"), "w") as fh:
    fh.write(f"""# v7 corpus -- what was excluded and why

`{S3RUN}/boxes/` contains corpus data EXCLUSIVELY. Everything below was moved to
`{S3RUN}/excluded/<reason>/` so no glob of `boxes/` can pick it up. The corpus is
defined by `MANIFEST.tsv.gz`; treat anything absent from it as not-corpus.

## `wrong_config_100ms_1world`

The first density canary ran the SUPERSEDED teacher: `--search-time-ms 100` with
ONE world. Sally changed the config to 50ms x 2 worlds mid-campaign, which
invalidated it. ~1,283 games. These are real games of a DIFFERENT teacher; mixing
them in would contaminate the value targets with a different search distribution.
The prefix also carries a `WRONG_CONFIG_DO_NOT_HARVEST` marker.

## `c1_density_rungs_nonuniform`

The C1 density canary (correct 50ms x 2-world teacher) swept lane density across
64/96/128 in three rungs to find the throughput knee. The games are valid but the
teacher's CPU contention differs per rung -- at 128 lanes p95 game duration was
90.2s vs 66.7s at 96 -- so the corpus would carry a non-uniform slice. ~15k games.
Cheaper to drop them than to ship a corpus with an asterisk.

## What is IN the corpus

C2's mini-fleet (8 boxes) plus the full three-region ramp, every game at the
identical production config: `{FINGERPRINT}`.
""")

print("register written to", OUT)
