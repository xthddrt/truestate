# Teacher-game data generation — run log & reproduction recipe

Run 1 (`farm1`), 2026-08-09. **449,899 games** of gen9randombattle, teacher = v6
champion at 50 ms / 1 world, both sides logged. Corpus lives at
`s3://pokebot-valuenet-389825051723/truestate/farm1/box-<1..65>/`.

This file is the recipe for doing it again (another 500k teacher games, RL
rollouts, whatever comes next). The post-mortem on *why it ran below
projection* is in `POSTMORTEM_RUN1.md`; read that before re-running, because
several of the settings below are known-suboptimal and are only recorded here
for exact reproducibility.

---

## What was pinned

| Thing | Value | Why it matters |
|---|---|---|
| Showdown | `pokemon-showdown-latest` @ `f0039f5` (2026-08-08) | freshest randbats team generator. Packed into the tarball renamed as `pokemon-showdown/`, so nothing on the box knows the difference. |
| Conformance Showdown | `pokemon-showdown/` @ `6a1836d`, untouched | ground truth for the correctness loop; version skew there reads as false findings. Only delta between the two: 4 lines of Spicy Spray `isNonstandard:"Future"`. randbats `sets.json` + `teams.ts` are byte-identical. |
| Teacher net | `valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin` | |
| Teacher config | `--search-time-ms 50 --search-parallelism 1 --search-pool-workers 1 --selection-argmax-only --tera-gate-per-mon 0.001 --tera-gate-visit-frac 0.3333` | `truestate/farm/lane.py` |
| Code bundle | `s3://…/truestate/farm1/code-20260809-f0039f5.tar.gz` | **frozen copy** — `pack_code.sh` overwrites the live `code.tar.gz` key, so this snapshot is the only way back to exactly what run 1 executed. |
| AMI | `ami-0287b59d88f3fe375` (us-east-2) | copies: `ami-09e41b4da286f446c` (us-east-1), `ami-090bdb6d8c1222525` (us-west-2) |

## Fleet as it actually ran

65 spot boxes, 16 vCPU each (`c7a.4xlarge` family), 96 lanes/box, 16 local PS
servers/box (6 lanes each), 2 foul-play processes per lane.

Spot vCPU quota is **per region**, which is what forced the three-region split:

| Region | Quota | Boxes | SG | Key |
|---|---|---|---|---|
| us-east-2 | ~496 vCPU | 1–31 | `sg-024075dbfb3236454` | `pokebot` |
| us-east-1 | 300 vCPU | 32–40, 49–57 | `sg-095f0d0b0b2e3bf03` | imported |
| us-west-2 | 256 vCPU | 41–48, 58–65 | `sg-06f5f185337f11a7f` | imported |

## Reproducing it

```bash
cd /Users/sallyliu/pokemon-fast-bot/truestate/farm/cloud

# 1. pack + upload code (defaults to pokemon-showdown-latest, renamed in-tar)
bash pack_code.sh

# 2. launch per region — ANY_AZ=1 spreads across AZs (a single AZ's spot pool
#    exhausts long before the region's; run 1 hit a hard capacity wall at 31
#    boxes pinned to us-east-2b)
REGION=us-east-2 ANY_AZ=1 BOXES=31 BOXES_ONLY="$(seq 1 31)"  LANES_PER_BOX=96 GAMES_PER_BOX=20834 SKIP_PACK=1 bash launch_fleet.sh
REGION=us-east-1 ANY_AZ=1 BOXES=65 BOXES_ONLY="$(seq 32 40) $(seq 49 57)" LANES_PER_BOX=96 GAMES_PER_BOX=20834 SKIP_PACK=1 bash launch_fleet.sh
REGION=us-west-2 ANY_AZ=1 BOXES=65 BOXES_ONLY="$(seq 41 48) $(seq 58 65)" LANES_PER_BOX=96 GAMES_PER_BOX=20834 SKIP_PACK=1 bash launch_fleet.sh

# 3. supervisor: 60 s poll, relaunches reclaimed boxes IN THEIR OWN REGION
BOXES=65 LANES_PER_BOX=96 GAMES_PER_BOX=20834 nohup bash farm_supervisor.sh > supervisor.log 2>&1 &

# 4. stop early at a target (kill the supervisor FIRST or it fights the drain)
pkill -f farm_supervisor.sh
bash drain_fleet.sh            # polls, writes /opt/DRAIN, waits, hard-terminates stragglers
```

**Counting progress.** Never list the whole prefix — the bucket holds ~1.5M
objects and a recursive scan takes >5 min and gets slower every run. Count per
box in parallel:

```bash
for n in $(seq 1 65); do
  (aws s3 ls "s3://$BUCKET/truestate/farm1/box-$n/farm/" --recursive | grep -c teams.json > /tmp/c/$n) &
  [ $((n % 16)) -eq 0 ] && wait
done; wait; cat /tmp/c/* | paste -sd+ - | bc
```

## ⚠ Run 1 games are TRAINING-ONLY — set `--log-level DEBUG` next time

Run 1 launched lanes at `lane.py`'s default `log_level="INFO"`, so the saved
per-side logs contain **only INFO lines** — no `DEBUG` websocket frames and no
`|`-prefixed PS protocol at all. The conformance checker replays the protocol
stream, so **none of the 449,899 games can be swept for engine correctness**.
The dual-use plan was real but needed a flag that was never wired in; the games
cannot be recovered after the fact (MCTS decisions at 50 ms are not
reproducible, so they cannot be re-simulated).

The fix is one argument. `run_farm.py`/`lane.py` already accept it:

```bash
--log-level DEBUG        # per lane; makes every game dual-use
```

Verify on the FIRST game of any new run before letting the fleet ramp:

```bash
grep -c '^DEBUG' <game>.p1.log     # must be > 0
grep -c '^|'     <game>.p1.log     # PS protocol frames; must be > 0
```

Version skew is NOT a blocker for dual-use: the farm's `pokemon-showdown-latest`
(`f0039f5`) differs from the pinned conformance checkout (`6a1836d`) in exactly
two places — a `!this.isActive` status guard in `sim/pokemon.ts`, and Spicy
Spray's burn branch in `data/abilities.ts`. Spicy Spray is
`isNonstandard: "Future"`, i.e. unreachable in any format. randbats `sets.json`
and `teams.ts` are byte-identical. So a DEBUG-logged farm corpus can be swept
directly against the pinned baseline.

Storage cost: DEBUG roughly doubles log size (~460 KB → ~1 MB per side). Budget
~1 TB per 500k games, and tarball per server group rather than storing three
loose objects per game.

**Verified on a real DEBUG-logged farm game** (`lane.py --lane 90`, local
server): 310 DEBUG lines, 520 protocol frames, and `check_replays.py` replays
it and asserts **37 of 37 resolution blocks, 0 hard / 0 soft, 86% non-vacuous
coverage**. `lane.py` also now writes the checker's nested
`teams.{p1,p2}.{name,id,team}` shape alongside the flat `p1`/`p2` keys harvest
reads, so one file serves both consumers.

**RESOLVED 2026-08-11 — exact-damage membership now engages on farm games.**
The 0-events cause was NOT user-side binding (that was always correct: the
checker derives `user_pid` from the first `|request|` frame, filename-
agnostic). It was sidecar path resolution: `damage_membership.py`'s
`sidecar_path_for_log()` turned `<gid>.p1.log` into `<gid>.p1.teams.json`,
which never exists — the farm writes one per-game `<gid>.teams.json`. Fixed
with an existence-first fallback that strips the `.p1`/`.p2` perspective
suffix; `_synthopp` corpora resolve byte-identically to before (gate suite
95/95 clean, c158/c161/c166 outputs diff-identical). Verified on 42 farm logs
(21 games × both perspectives): 294 events, 101 in-scope, 100% exact-member
on non-lethal events (+0 HP histogram), 0 diverged; member rate 87.1% vs
~87-90% on synthetic corpora. Farm corpora are now FULL correctness rounds.
One remaining wrinkle: the checker reads plain `.log` only (`protocol.py`
uses `open()`), so `.log.gz` farm archives must be decompressed before
sweeping.

## Output layout

```
box-<n>/READY                     box booted
box-<n>/reclaim_notice.json       spot 2-minute warning, if it came
box-<n>/DRAINED                   clean stop
box-<n>/run.log                   full bootstrap + farm stdout
box-<n>/farm/g<k>/                one dir per server group (k = 0..15)
    manifest.jsonl                one line per COMPLETED game:
                                  {game_id, lane, winner, turns, duration_s,
                                   boot_s, battle_tag, format, ok}
    failures.jsonl                FAILED games
    <ts>-l<lane>-<seq>.p1.log.gz  both sides' battle logs
    <ts>-l<lane>-<seq>.p2.log.gz
    <ts>-l<lane>-<seq>.teams.json true teams — the reveal-head answer key
    rows/                         per-decision infostate rows
```

Three S3 objects per game. At 450k games that is ~1.35M objects, and that
object count is itself a problem — see the post-mortem.

## Harvest

`truestate/harvest.py <farm_dir> <outdir>` joins rows → labeled shards
(`shard-NNNN.jsonl.gz`, ≤50k rows). It fills `win` from the manifest,
`opp_action` from the other side's same-turn row, and `reveal_species` from
teams.json. Run it **per box** — shard filenames collide across boxes, so give
each its own output dir and hand the trainer a glob.

Two joins that were broken and are now load-bearing (don't "simplify" them):
rows carry the server's **battle tag** while the manifest carries the farm's
own **game id**, resolved via directory name → alias → raw; and single-game
`teams.json` sidecars carry no id inside, so the **filename** is the only
carrier.

`team_pair_audit` hashes each game's (p1, p2) species pair and reports exact
collisions — the no-reused-team-pairs guarantee. Any duplicate at this scale
means a PRNG seeding defect and must be surfaced, not assumed away.

## Measured results, run 1

| | |
|---|---|
| Final corpus | **449,899 games**, 65 boxes, ~2 h 20 m wall |
| Per-box spread | 2,443 – 11,152 (median 6,276) |
| Mean game | ~34 turns, ~42 s |
| Rows/game | ~69 (both sides) → ~31M rows |
| Best measured box | 10,050 games/hr — exactly canary |
| Worst measured box | 720 games/hr, at low CPU load (unexplained; see post-mortem) |
| Peak fleet rate | ~459,000 games/hr |
| Projection | 507,000 games/hr — **never sustained** |

Ablation pools cut from this corpus (nested, val disjoint):

| Run | Boxes | Games |
|---|---|---|
| `g100k` | 1–13 | 126,788 |
| `g250k` | 1–33 | 309,455 |
| `g500k` | 1–61 | 438,382 |
| val | 62–65 | 11,517 |

Cut future pools by **cumulative game count**, not box index — per-box counts
are uneven because relaunched boxes restart from zero.
