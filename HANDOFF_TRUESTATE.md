# Handoff — true-state net + conformance campaign

**Written 2026-08-10 (Sally's timezone: CST, UTC−6).** For a fresh Claude
session with no context. Two parallel tracks; both are at clean stopping
points, nothing is running anywhere (local or AWS — verified zero instances in
us-east-2 / us-east-1 / us-west-2 at write time).

The user is Sally. Her standing rules live in `~/.claude/CLAUDE.md` and the
auto-memory index; the load-bearing ones: do exactly what is asked, 80/20
always, Pokemon Showdown's source is ground truth for engine behaviour, damage
approximations must stay 2-branch (alive/dead — never fan rolls), subagents
never weaker than Opus, canary before every expensive run, and **every 100k
conformance round must be fixed to 0/0/0 before the next round launches**.
Goal on file: two CONSECUTIVE clean 100k rounds, streak resets on any fix.

---

## TL;DR of where things stand

| Track | State |
|---|---|
| 1 — engine conformance | Rounds 1–8 fully fixed: **0 hard / 0 soft / 0 diverged**, 93-game regression suite all clean, no exceptions list. Round 9 (FIRST=157) unblocked but NOT launched. Streak 0/2. |
| 2 — true-state net | Trained (1 epoch, 3 pools), evaluated, wired into live play, dueled: **−296 Elo vs v6** at 25ms/1world (52 paired games, CI [−491, −189]). Next step Sally chose: **spec an RL loop** (not yet written — she wants Fable for that planning). |

---

## Track 2 — the true-state net

### What it is
A 3.43M-param set-transformer (13 tokens = 12 mons + global) that plays from
the TRUE information state — unrevealed opponent slots stay genuinely unknown.
No world sampling, no search: one forward pass per decision (**~3 ms**: 0.28
encode + 2.62 forward, single thread). Four heads: policy (15-slot action
space, illegal masked), value (P(win), BCE), opponent-action (aux, w=0.3),
reveal (aux, w=0.2).

Code: `truestate/{model,tensorize,train,harvest,validate_shards,eval_policy}.py`,
row schema in `truestate/SCHEMA.md`, action space = 0-3 moves, 4-7 tera, 8-12
switches (party order, non-active), 13 struggle, 14 recharge.

### Training data (all in S3, bucket `pokebot-valuenet-389825051723`)
- **451,255 games / 32.98M rows**, teacher = v6 champion at 50ms/1-world,
  generated on a 65-box spot fleet in ~2h20m. Recipe + measured results:
  `truestate/farm/DATA_GENERATION.md`. Why it underperformed projections:
  `truestate/farm/POSTMORTEM_RUN1.md` (root cause: every bot logged into
  play.pokemonshowdown.com; 19.9% login failures burned 62% of lane-time.
  FIXED: `FP_LOCAL_LOGIN=1`, now default in the farm).
- Harvested shards: `s3://…/truestate/ablation1/shards/box-<1..65>/`.
  Labels verified: 73.09 rows/game, 0.23% unresolved, 0 duplicate team pairs.
- **These games can NOT be used for conformance sweeps** — they were logged at
  INFO (no protocol frames). Fixed for future runs (DEBUG is now the default in
  `truestate/farm/lane.py` + `run_farm.py`); verification one-liner in
  DATA_GENERATION.md. Version skew latest-vs-pinned PS is a non-issue
  (only delta: Spicy Spray, `isNonstandard: "Future"`).

### Data-scaling ablation (1 epoch each, shared 11.5k-game val pool)
| pool | games | policy top-1 | value AUC | value ECE | val loss |
|---|---|---|---|---|---|
| g100k | 127k | 0.423 | 0.806 | 0.014 | 3.744 |
| g250k | 309k | 0.458 | 0.813 | 0.012 | 3.649 |
| g500k | 438k | **0.475** | **0.816** | **0.011** | 3.600 |

Read: value head ~saturated at this size; policy still climbing. CONFOUND:
1 epoch means g500k also took 3.5× more optimizer steps — data vs steps is
untested. Cheapest decisive experiment: g100k × 3.5 epochs (~6h CPU).
Checkpoints: `s3://…/truestate/ablation1/runs/g{100k,250k,500k}/ckpt.pt`;
local copy of g500k: `truestate/ts_g500k.pt`.

v6 comparison for the value head: v6's recorded val_value is 0.5003 vs ours
0.5176 BCE — but v6 evaluates DETERMINIZED states (full teams known) on a
different corpus, so the numbers are not commensurable. Ours closes 25% of the
gap from know-nothing (0.6927) to perfect, at true information.

### Live play integration (working, verified)
- `foul-play/fp/truestate_policy.py` — loads ckpt, one forward pass,
  slot→decision decode, returns None on any doubt → falls back to search
  (can never emit an illegal command).
- `--truestate-net <ckpt>` flag; hook in `fp/run_battle.py::async_pick_move`.
- `truestate/farm/lane.py` env knobs: `FARM_TRUESTATE_NET` (path),
  `FARM_NET_SIDE` (a=p1 challenger / b=p2 acceptor), `FARM_SEARCH_MS`,
  `FARM_WORLDS` (v6 side's strength).
- Verified on real local-server games: 23-38 decisions/game all from the net,
  0 fallbacks, 0 illegal moves, imperfect information confirmed real (opponent
  team revealed gradually; opponent HP only ever %).

### Duel result (the headline number)
`truestate/duel.py` (100 pairs, alternating sides) + `duel_canary.py`
(gate: N consecutive clean games, validates per-game that the net played
its assigned side only — Sally's requested protocol before any cloud run).

**net vs v6 @ 25ms / 1 world: 8–44 after 52 games = −296 Elo, 95% CI
[−491, −189].** Consistent both sides (5-24 as p1, 3-20 as p2). Run killed at
52 games by Sally — conclusion settled, remaining games only tighten the CI.
Games in `/tmp/duel_25ms_100pairs/` (may not survive reboot).

Interpretation agreed with Sally: undertrained (1 epoch, top-1 0.475) and
unarmed (the strong value head is never consulted by argmax-policy play; at
3ms it could sit INSIDE MCTS as prior/evaluator). Gap is lookahead, not
information handling.

### NEXT STEP Sally has chosen
**Spec an RL loop** to push the bot to its ceiling. NOT YET WRITTEN — she
stopped the session to do this planning on Fable. Inputs the spec should use:
the three bullets above, reward = absolute P(win) (her standing direction,
memory `net-native-direction`), assets below, constraints below.

Constraints: **no GPU quota** (G/VT limit is 0; request pending her console
action — ask for 16 vCPU = one g6.4xlarge, justification text was provided and
cites the 400–1000 vCPU CPU history). CPU training measured 1,550 rows/s at 32
threads; 64 threads is SLOWER (dispatch-bound model) — cap threads ~32.
On-demand vCPU quotas: 64 (us-east-2) / 32 (us-east-1) / 32 (us-west-2);
spot ~496/300/256. Training runs on spot were killed by reclaims → use
on-demand for unresumable runs, or add checkpoint-resume.

---

## Track 1 — engine conformance campaign

### Method (proven over 8 rounds, ~207 patches)
1. `gate5_chain.sh` generates fresh 10k-game corpora on cloud boxes and sweeps
   them (`FIRST=<n> COUNT=<k>`; **REGION env now supported**; it now REPACKS
   the code bundle to S3 before every round — see "stale bundle" below).
2. Findings → repro games extracted to `ladder-games/analysis/repro/c<NN>/`.
3. Fix wave = Workflow: audit (Opus xhigh, diagnose-only, cite PS file:line)
   → adversarial verify (was Fable xhigh; now **Opus max — Sally is near her
   weekly Fable limit**, memory `no-fable-use-opus`). Verifier must open the
   PS sources itself (`ps_verified`) and re-derive any fold arithmetic
   (`arithmetic_rederived`); `revised_patches` is always the COMPLETE list.
4. `apply_patches.py` → `cargo test` (1907 passed / 0 failed is baseline;
   `policy_arm_slots_match_python` may fail without PE_NN_WEIGHTS — known,
   environmental) → maturin wheel rebuild → reinstall → re-run repro games →
   `verify_all_findings.sh` (93 games, ALL must be clean) → next round.
5. `round_supervisor.sh` automates round→round on clean verdicts
   (FIRST/STREAK/NEED env), exits on findings/stall. State:
   `round_state.json` = `{"first":157,"streak":0,"need":2}`.

### Status: rounds 1–8 all at 0/0/0
Round-by-round (hard/soft/diverged as found): r6 3/1/0 → r7 8/3/1 → r8
16/25/1 → after fix waves + the residual-5 wave: **everything clean, 93-game
suite green, no exceptions list**. Notable root causes this session: Clear
Smog boost-wipe mis-slotted (PS step 3 vs AfterHit), Multiscale baked
once-per-move instead of per-hit, JS `Math.round` (half-up) vs Rust (banker's)
in damage, Tera Blast / Weather Ball type resolution, Anger Shell tracker
defect, Disguise busting on a MISS, and a missing decision threshold: the
attacker's post-drain/recoil HP was never compared against the DEFENDER'S
pending incoming move, so surviving-roll branches vanished (fixed inside the
existing threshold-cell machinery, 2-branch preserved).

### The stale-bundle incident (important context for round 9)
Rounds 7–8 swept a code bundle frozen BEFORE ~180 patches + the
Dancer/choicelock tracker fix: 18 of round 8's 41 findings were re-reports of
already-fixed code. `gate5_chain.sh` now repacks/uploads the tree at the start
of every round. **Round 9 (FIRST=157 COUNT=10) is therefore the first honest
test of the current engine.** It was launched once and KILLED (Sally: fix all
findings before the next round — the 5 residuals were open then; they are now
fixed). Relaunch is one command:
```bash
cd /Users/sallyliu/pokemon-fast-bot
REGION=us-east-2 FIRST=157 COUNT=10 nohup bash foul-play/tools/conformance/gate5_chain.sh > foul-play/tools/conformance/round_f157.log 2>&1 &
cd foul-play/tools/conformance && FIRST=157 COUNT=10 STREAK=0 NEED=2 nohup bash round_supervisor.sh > supervisor_rounds.log 2>&1 &
```
(The existing `round_f157.log` is from the killed launch; the chain overwrites it.)

### Known-open engine issue (not sweep-visible)
Choicelock has no BeforeMove FAIL channel: after a Dancer copy of a foreign
move, the engine executes moves PS would refuse, and never clears the
resulting all-slots disable until switch-out. Invisible to the replay checker
by construction (checker rebuilds state each turn and only flags
observed-but-missing events); LIVE MCTS does see it. Deferred with full
diagnosis in the rounds-7+8 wave output. Worth its own fix before serious
ladder play.

---

## Verbatim commands (the ones that get re-typed)

```bash
# fast wheel rebuild after engine edits
cd /Users/sallyliu/pokemon-fast-bot/poke-engine/poke-engine-py && \
PATH="/Users/sallyliu/pokemon-fast-bot/foul-play/.venv/bin:$PATH" \
CARGO_TARGET_DIR=/Users/sallyliu/pokemon-fast-bot/poke-engine/target \
maturin build --release --features poke-engine/terastallization --no-default-features && \
cd ../../foul-play && .venv/bin/pip3 install --force-reinstall --no-deps \
  ../poke-engine/target/wheels/poke_engine-0.0.59-cp312-cp312-macosx_11_0_arm64.whl

# full regression suite (93 games, must be all clean)
cd /Users/sallyliu/pokemon-fast-bot/foul-play/tools/conformance && bash verify_all_findings.sh

# one repro game
cd /Users/sallyliu/pokemon-fast-bot/foul-play && FP_MEMBERSHIP_REPLAY=1 \
.venv/bin/python check_replays.py <LOG> --teams-dir <DIR> --damage-tolerance 0 --by-turn

# duel canary then duel (local server first: PS_DIR=pokemon-showdown-latest bash truestate/farm/server.sh 8125)
cd /Users/sallyliu/pokemon-fast-bot/truestate && \
../foul-play/.venv/bin/python duel_canary.py --need 5 --ms 25 --worlds 1 --net ts_g500k.pt --port 8125 && \
../foul-play/.venv/bin/python duel.py --pairs 100 --net ts_g500k.pt --ms 25 --worlds 1 --lanes 6 --port 8125

# pre-training shard validation (~100x faster than finding data bugs in training)
cd /Users/sallyliu/pokemon-fast-bot/truestate && \
../foul-play/.venv/bin/python validate_shards.py '<dir-or-glob>' --jobs 4
```

## Traps that cost real time this session (do not rediscover)
- **Dry-run cannot verify quota.** It passed for GPU boxes whose real limit
  was 0, and for on-demand launches that then failed. Only a real launch tells.
- **torch + fork deadlocks** at pool shutdown (parent parks in futex_do_wait,
  workers orphaned, 0% CPU, empty log). Use `mp.get_context("spawn")` — and
  spawn cannot run from a heredoc/`<stdin>`; tests need a real .py file.
- **Worker-returned tensors cost ~7 FDs per ROW** unless stacked inside the
  worker (`torch/multiprocessing/reductions.py DupFd`). Stack per shard;
  `ulimit -n 65535` as belt-and-braces.
- **Python dict rows ≈ 14 GB per million**; encoded tensors 4.98 GB/M.
  `RowDataset.from_shards` streams per-shard so peak = one shard.
- **zsh does not word-split unquoted vars** (`for x in $LIST` runs once);
  `wait -n` unsupported; no `timeout` on macOS; heredoc `$` needs escaping
  inside unquoted outer heredocs (user-data generators).
- **Recursive S3 listing of the whole bucket takes >5 min** (~1.5M objects);
  always list per-box prefixes in parallel.
- **Silent watchdog death**: `nohup`'d monitors exit unnoticed. Run monitors
  as tracked background tasks (notification on exit) and make the WORKLOAD
  write heartbeats (train.py prints rows/s + ETA every 200 batches; the
  train boxes ship train.log to S3 every 2 min; boxes upload dmesg +
  cloud-init on exit and only claim TRAIN_DONE if ckpt.pt exists).
- **Everything the fleet writes to one S3 key gets clobbered on relaunch**
  (manifests lost → 58% of winners; recovered from logs). Incarnation-unique
  prefixes for any future fleet; `harvest.py` also recovers winners from p1
  logs and qualifies game ids by server group (`g<k>/…` — lanes number
  per-group, ids collide across groups: 70% of games silently merged before
  the fix).

## Where everything lives
- Engine: `poke-engine/` (git repo, 13 uncommitted files (the ~207 patches touch few files) — consider
  committing). Wheel: `target/wheels/…cp312…whl`.
- Bot: `foul-play/` (tracker `fp/battle_modifier.py`, checker `fp/replay/`,
  infostate `fp/infostate.py`, net policy `fp/truestate_policy.py`).
- PS pinned ground truth: `pokemon-showdown/` (6a1836d, READ-ONLY);
  farm/latest: `pokemon-showdown-latest/` (f0039f5).
- Conformance: `foul-play/tools/conformance/` (chains, supervisor, specs,
  round logs); repro corpus `ladder-games/analysis/repro/c<NN>/`;
  symbol index `ladder-games/analysis/symbol_index.json`.
- True-state: `truestate/` (+ `farm/`, `farm/cloud/`).
- S3: bucket `pokebot-valuenet-389825051723` — `truestate/ablation1/`
  (shards/runs/stats), `truestate/farm1/` (raw 451k games), `g<N>.tar.gz`
  (sweep corpora), `code.tar.gz` (sweep bundle, auto-repacked), frozen farm
  bundle `truestate/farm1/code-20260809-f0039f5.tar.gz`.
- AWS: probe-cli user (no service-quotas perms, no pricing perms).
  SGs/AMIs per region are in DATA_GENERATION.md's table.
