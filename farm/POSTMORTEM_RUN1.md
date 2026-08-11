# Farm1 Post-Mortem — 65-box teacher-data fleet, 2026-08-10

(Times UTC as stamped in logs; 02:00 UTC = 20:00 CST Aug 9.)

## 1. What we got

**~450k games produced, only 249,974 of them indexed, vs a 1M-in-2h projection — 29% of plan.** The 449,899 headline and 249,974 manifest count are both real: 33 spot-relaunched boxes reused the same S3 prefix and `aws s3 sync` overwrote their pre-reclaim manifest.jsonl, orphaning ~199,925 completed games whose artifacts (teams.json, rows/, p1/p2 logs) are still in S3 (measured: box-1 has 10,989 teams.json but a 4,682-line manifest; fleet g0 sample shows 44.0% of artifacts belong to superseded incarnations). The brief's per-box range 2,443–11,152 counts both incarnations; manifests alone show 1,925–6,287. The 29% factors cleanly: 0.73 (fleet assembly/uptime) × 0.40 (within-box efficiency) = 0.29 (measured). Per-game speed was never the problem: successful games ran 34.8s mean, 103.5 games/lane-hour vs canary's 110, flat from first game to last.

## 2. Why it underperformed (ranked by impact)

### #1 — Public login endpoint + 900s zombie timeout: 62–63.5% of all lane-time burned. MEASURED.
Every bot process logs in against `https://play.pokemonshowdown.com` (`foul-play/fp/websocket_client.py:60-63`, hardcoded, no override) even though the games run on local `--no-security` servers. Under fleet load that endpoint returned Cloudflare 520/522s. **19.9% of all 312,126 attempts (62,152) died at login** — 300/300 sampled failure logs across all 65 boxes are this one failure, no other error string exists in the corpus. Two flavors:

- **`timeout` (16,241)**: challenger dies at login in ~2s; acceptor has already logged in and waits forever for a challenge; `lane.py`'s wait loop has no cross-process death check, so the lane parks the full 900s (measured durations 904–949s, all turns=0, battle never started). **4,099 lane-hours = 62% of the fleet's 6,606 total lane-hours.** At 34.8s/game that is ~424,000 forgone games — essentially the whole canary-to-fleet gap.
- **`acceptor_never_ready` (45,911)**: acceptor itself dies at login, cheap (median 3.75s, 0.6% of lane-time), but `run_farm.py` retries with zero backoff, so failing lanes hammered the failing endpoint at 5–9x the healthy request rate (56% occurred in streaks of ≥3).

**This also fully explains the end-of-run collapse and the low-load paradox** (measured via lane-timeline reconstruction, validated ±few min on box-43): every one of the 65 boxes peaked at **95–96 of 96 lanes simultaneously parked in 900s timeouts**; in the final 20 minutes boxes sat at 92–96 stuck lanes — CPU-idle (box-1: load 7.25 on 16 vCPU), producing ~0. That is the 459k/hr → 12k/hr cliff.

**Why the canary missed it**: fleet-size-dependent. One box makes ~5.5 login req/s; 65 made ~360 req/s (624k POSTs in 2.3h). Box-43 had zero failures for its first 150 attempts; its first burst lands at ~02:01, the instant 29 more boxes came up. Boxes launched 02:02+ failed from attempt #1 (box-65: 52.2%). Failure bursts are wall-clock-synchronized across all boxes and all 16 servers per box — shared external dependency, not box-local. **UNDETERMINED**: whether our load caused the 522s or PS had a coincidental outage (timing strongly suggests our load — INFERRED). The fix is identical either way.

### #2 — Fleet was never fully assembled: ~27% of wall-clock had no fleet. MEASURED.
Regions launched sequentially, not concurrently: us-east-2 READY ~00:55, us-east-1 01:41 (+46 min), us-west-2 02:15 (+80 min); `launch_fleet.sh` also serializes per-box `run-instances` calls. The 01:59:46–51 spot reclaim took out all 31 us-east-2 boxes in a 5-second window (cheapest-AZ pin put 30/31 in us-east-2c) and each relaunch restarted its game counter from zero. Realized: ~106 productive box-hours of 145.6 possible = 73% (or 45% counting only final-incarnation lane-time — the two probes use different denominators; both are stated correctly). The reclaim churn itself was cheap (~2 box-hours dead time, ~2%); the cost was wave assembly + counter reset, not the reclaim.

### #3 — The projection itself was 2.5–3.3x inflated. MEASURED.
The canary's measured window covers roughly minutes 5–15 of a fresh box and is shorter than a single 908s timeout, so it structurally could not observe a failure; it also ran with S3 sync disabled (canary carve-out in bootstrap.sh), so it never paid the sync cost. Boxes matched the canary exactly while healthy — box-42 did 10,436 games/hr for its first 18 min (canary: 10,560), box-23 measured live at 10,050 — then fell to ~3,150–4,300/hr once the failure regime started. The knee at 96 lanes is real; the 10,560 steady-state number was not.

### #4 — Manifest overwrite: 44% of the corpus unindexed. MEASURED. Data-loss, not throughput.
Covered in section 1. `bootstrap.sh` sets `S3_PREFIX=box-$n` with no incarnation component; relaunch's fresh short manifest.jsonl syncs over the predecessor's. Same latent race exists for supervisor duplicates (boxes 33/34 had a duplicate overwrite their READY marker). **~200k games recoverable at zero recompute** — artifacts survive; `lane.py`'s `_scan_log` already does the parse needed to rebuild manifest lines.

### #5 — Secondary, quantified, real:
- **S3 sync degradation**: 5.23 objects/game → 2.35M objects fleet-wide; the 60s sync loop measured degrading to 74→134s within an hour and 10–20 min batches late-run. Its contribution to the collapse **cannot be separated** from #1's lane-parking (no resource samples or server logs were uploaded in farm mode — the farm ran with effectively zero observability; every rate in this report was reconstructed from S3 LastModified). Hard wall for any continuous RL run regardless.
- **Instance mix**: m7a.4xlarge (64 GiB) beat c7a (32 GiB) by +13% at identical vCPU; the lone c6a was −15–23%. Box is memory-shaped at 96 lanes.
- **Per-game boot**: 4.0s of every 34.2s game is process spawn + login handshake = ~12% of productive lane-time (296 lane-hours).
- **NOT causes** (measured, ruled out): CPU saturation, engine slowdown, lane over-subscription, retry/budget accounting (attempt ceiling never approached), dead lanes (all 96 lanes alive on every box inspected), per-box hardware defects (failures uniform across all 16 servers and 6 lane-indices).

**Probe disagreement, unresolved**: bootstrap cost. One probe measured launch→READY at 19–35s (n=63, EC2 LaunchTime vs READY LastModified) and calls AMI-baking not worth it (0.5% of capacity); another infers 2–5 min for npm ci + node build from the 2m37s–7m17s reclaim→READY gaps. run.log has no timestamps, so this cannot be settled from the archive. Either way it is <8% and dominated by #1–#3.

## 3. Fixes for the next run

**Must fix (in order):**

| # | Change | Gain | Work |
|---|--------|------|------|
| 1 | Never touch play.pokemonshowdown.com: env override `FP_LOGIN_URI` in `fp/websocket_client.py:60-63`, use the local `--no-security` path (`/trn name,0,` with empty assertion) set from `lane.py`; block the public host in SG egress so it can't regress silently | Removes 100% of the 62,152 failures; ~2.7x throughput, back to canary rate per box | ~1–2h |
| 2 | `lane.py`: cross-process death watchdog (either proc exits pre-battle → kill both within ~30s) + drop `--timeout-s` 900 → 180–300 (successful p90 = 45.8s) | Caps ANY future failure class at minutes, not 15; protects the 62% of lane-time #1 burned | ~1h |
| 3 | Incarnation-unique S3 prefix: `box-$n/$INSTANCE_ID/...` (one line in launch_fleet.sh/bootstrap.sh); write `manifest-$RUN_ID.jsonl`; bootstrap refuses to start if READY exists with a different instance id | Prevents 44%-of-corpus index loss; makes supervisor duplicates harmless | 1 line + small |
| 4 | **Recover this corpus now**: rebuild the ~200k missing manifest lines from surviving `rows/` + `*.teams.json` + p1/p2 logs (reuse `_scan_log`) | +80% corpus size, zero recompute (~2,350 LIST requests) | ~half day |
| 5 | Launch all regions concurrently, one `run-instances --count N` (or create-fleet) per region; `ANY_AZ=1` on initial launch too — or just use on-demand for a 2h batch (~$70 delta at list price, INFERRED) | +27% box-hours, kills correlated reclaim | ~1h |
| 6 | Fail-loud: rolling failure rate >2% over last 200 attempts → banner + self-drain; supervisor stall alarm (no manifest growth 3 min = incident); 30s heartbeat.jsonl (loadavg/mem/df/proc counts/games_done); timestamp run.log; put completion timestamp in manifest records | 20% failure rate visible at minute 5 instead of post-mortem; next incident diagnosable | ~15 lines |
| 7 | Canary policy: ≥60 min rung, ≥20 min warm, report last 15 min, sync ENABLED (delete the canary carve-out), 6–8 boxes across ≥2 regions, gate on empty failures.jsonl | Projections you can trust; catches fleet-scale effects | config only |

**Nice to have:**

| Change | Gain | Work |
|--------|------|------|
| Persistent bot pairs: run-count N per pair, amortize spawn+login over ~200 games (lane.py hardcodes `--run-count 1`) | +10–13% (the top lever once failures are gone) | ~1 day |
| Exponential backoff + jitter in `run_farm.py` worker on failed attempts | Defense vs any transient dep (moot after fix 1) | ~10 lines |
| S3 output redesign: keep p1/p2 logs only for failed games (−43% objects), roll rows into per-group tar.zst every 5 min/256 MB, `s3 cp` finished rolls instead of `sync` | 200x fewer objects, O(new data) upload; required for continuous RL | ~half day |
| m7a first in TYPES, drop c6a | +13% / avoids −23% outlier | 1 line |
| SQS work-chunk queue instead of GAMES_PER_BOX (visibility timeout = failure detector) | Authoritative fleet progress; no lost quota on death, no idle-at-target | ~1 day |
| In-process BattleStream harness (for the RL run): no PS server, no websocket, no login, no challenge race | Eliminates both failure classes structurally + the 160-node-proc memory hog | multi-day, structural |
| AMI with node_modules + dist + venv baked | Disputed value (19–35s vs 2–5 min measured/inferred, see above); do it only if RL-era spot churn makes relaunches frequent | ~half day |

## 4. What to keep

- **96 lanes/box.** The knee is real; per-game speed was flat all run (103.5 vs 110 games/lane-hour, early-vs-late duration ratio 0.98–1.05 on every box checked). Do not reduce lanes; retire that hypothesis.
- **The engine and teacher config** (v6, 50ms, 1 sample) — 34.8s mean games, exactly as measured pre-fleet.
- **`run_farm.py`'s claim/budget logic** — failures correctly never consume the game budget; the attempt ceiling was never approached. Keep it; lift the same abstraction fleet-wide (SQS) later.
- **Lane scheduling** — lanes were never idle (0.93 median busy fraction); no dead lanes anywhere. Do not build a stalled-lane detector as a separate feature; fix 2 covers it.
- **The supervisor/relaunch concept** — once prefixes are incarnation-unique and the (already-fixed) liveness check works, spot relaunch is fine: reclaim dead time was only ~2% of capacity.
- **Spot itself for long-running fleets** — the reclaim was cheap; the correlated-AZ pin and the shared prefix were the actual costs, and both are one-line fixes.