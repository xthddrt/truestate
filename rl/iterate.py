#!/usr/bin/env python3
"""One RL iteration, end to end: generate -> harvest -> validate -> RL pass.

    python rl/iterate.py --ckpt truestate/ts_g500k.pt --out /tmp/rl/iter1 \
        --games 30 --lanes 3 --port 8123 \
        --opponents truestate/ts_g500k.pt --weights 0.2

Deliberately thin: it shells out to the tools that already exist (run_farm,
harvest, validate_shards, train --rl) and owns only the wiring between them.
The supervisor above it -- local loop or cloud poller -- decides WHICH
checkpoints go in the opponent list and what happens to the one that comes out.

The Showdown server is NOT started here (farm/server.sh does that): one server
serves every iteration, and a driver that owned it would restart it per pass and
reset the battle-tag counter, which is exactly the id collision harvest.py
documents at load_rows.

Games are batched by opponent rather than sampled per game: run_farm's lanes are
threads in one process and select their checkpoints from the environment, so a
per-game opponent would mean per-thread env. A batch of N games against opponent
X is the same corpus as N per-game draws of X, only with the randomness moved
out of the inner loop. Each opponent's batch is split evenly between the two
sides so the on-policy rows never come from one seat.

Game artifacts are PRESERVED, never cleaned up after harvest: <out>/farm/g*/
keeps every game's DEBUG per-side logs, teams.json and manifest, because those
logs are also the Track-1 conformance corpus (Sally 2026-08-11). That makes
--out a DURABLE path, not a scratch one -- local canary runs point it at
truestate/rl/canary_games/, cloud boxes tar <out>/farm into one
games-<box>.tar.gz per iteration. Generation deliberately does NOT pass
--log-level, so lanes keep their DEBUG default; INFO would strip the
`|`-protocol frames and make the whole corpus unsweepable.

Fails loud: any stage that fails writes FAILED.json into --out and exits 1.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
FARM = os.path.join(TS, "farm")
PY = os.environ.get("FARM_FP_PYTHON",
                    "/Users/sallyliu/pokemon-fast-bot/foul-play/.venv/bin/python")


def fail(out, stage, detail):
    with open(os.path.join(out, "FAILED.json"), "w") as f:
        json.dump({"stage": stage, "detail": detail, "t": time.time()}, f, indent=1)
    print("ITERATION FAILED at {}: {}".format(stage, detail), flush=True)
    sys.exit(1)


def run(cmd, out, stage, env=None, cwd=None, echo=True):
    """Run a stage, streaming nothing but keeping stdout for the caller."""
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True,
                       env=env or os.environ.copy(), cwd=cwd)
    if echo:
        tail = "\n".join((p.stdout or "").strip().splitlines()[-12:])
        if tail:
            print(tail, flush=True)
    if p.returncode != 0:
        fail(out, stage, "exit {}\n{}\n{}".format(
            p.returncode, (p.stdout or "")[-3000:], (p.stderr or "")[-3000:]))
    return p.stdout or ""


def plan(games, self_frac, opponents, weights):
    """-> [(group, opponent_ckpt, n_games, side)]; opponent None == self-play."""
    n_self = int(round(games * self_frac))
    rest = games - n_self
    if opponents:
        w = weights or [1.0] * len(opponents)
        tot = sum(w) or 1.0
        counts = [int(round(rest * x / tot)) for x in w]
        counts[-1] += rest - sum(counts)          # rounding lands on the last
    else:
        counts, n_self = [], games
    out, g = [], 0
    if n_self > 0:
        out.append(("g{}".format(g), None, n_self, "a"))
        g += 1
    for opp, n in zip(opponents, counts):
        for side, k in (("a", n - n // 2), ("b", n // 2)):
            if k > 0:
                out.append(("g{}".format(g), opp, k, side))
                g += 1
    return out


def generate(a, farm_dir):
    """Run every batch of the plan; -> (games_ok, games_failed, per-batch stats)."""
    ok = failed = 0
    batches = []
    for group, opp, n, side in plan(a.games, a.self_frac, a.opponents, a.weights):
        gdir = os.path.join(farm_dir, group)
        os.makedirs(gdir, exist_ok=True)
        env = dict(os.environ,
                   FARM_TRUESTATE_NET=a.ckpt,
                   FARM_TS_NET_B=opp or a.ckpt,
                   FARM_NET_SIDE=side,
                   FARM_TS_TEMP=str(a.temp),
                   FP_LOCAL_LOGIN="1")
        print("\n--- {}: {} games, ours=side {} vs {}".format(
            group, n, side, os.path.basename(opp) if opp else "SELF"), flush=True)
        # No --log-level: run_farm/lane default to DEBUG on purpose. Every RL
        # game must double as a Track-1 conformance corpus, and only DEBUG
        # carries the `|`-prefixed PS protocol frames the replay checker
        # replays. Run 1 shipped 449,899 games at INFO and none of them can be
        # swept for engine correctness (farm/DATA_GENERATION.md).
        so = run([PY, os.path.join(FARM, "run_farm.py"),
                  "--out", gdir, "--lanes", str(a.lanes), "--games", str(n),
                  "--port", str(a.port), "--emit-rows-dir", os.path.join(gdir, "rows")],
                 a.out, "generate:" + group, env=env, cwd=FARM)
        s = {}
        for line in so.splitlines():
            if line.startswith("SUMMARY_JSON "):
                s = json.loads(line[len("SUMMARY_JSON "):])
        ok += s.get("games_finished", 0)
        failed += s.get("games_failed", 0)
        batches.append({"group": group, "opponent":
                        os.path.basename(opp) if opp else None,
                        "side": side, **s})
    return ok, failed, batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="current policy checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--self-frac", type=float, default=0.75)
    ap.add_argument("--anchor", default=None,
                    help="anchor ckpt path; enables the stochastic-vs-anchor "
                         "telemetry computed from this iteration's manifests")
    ap.add_argument("--rl-lr", type=float, default=None)
    ap.add_argument("--opponents", default="",
                    help="comma-separated checkpoints for the non-self share")
    ap.add_argument("--weights", default="",
                    help="comma-separated shares matching --opponents "
                         "(e.g. 0.3,0.2); equal split when omitted")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--encode-jobs", type=int, default=2,
                    help="processes for row encoding (raise to ~half the "
                         "trainer box's vCPUs; encoding is pure Python and is "
                         "the wall-clock bottleneck, not the matmuls)")
    ap.add_argument("--name", default=None,
                    help="basename for the produced checkpoint; defaults to the "
                         "out dir's name. Must be UNIQUE across the run -- the "
                         "on-policy harvest filter matches on basename.")
    a = ap.parse_args()

    a.ckpt = os.path.abspath(a.ckpt)
    a.out = os.path.abspath(a.out)
    a.opponents = [os.path.abspath(x) for x in a.opponents.split(",") if x.strip()]
    a.weights = [float(x) for x in a.weights.split(",") if x.strip()]
    name = a.name or (os.path.basename(a.out.rstrip("/")) + ".pt")
    os.makedirs(a.out, exist_ok=True)
    for p in [a.ckpt] + a.opponents:
        if not os.path.isfile(p):
            fail(a.out, "setup", "missing checkpoint " + p)

    t0 = time.time()
    farm_dir = os.path.join(a.out, "farm")
    shards = os.path.join(a.out, "shards")
    run_dir = os.path.join(a.out, "train")

    games_ok, games_failed, batches = generate(a, farm_dir)
    if not games_ok:
        fail(a.out, "generate", "zero finished games")

    hcmd = [PY, os.path.join(TS, "harvest.py"), farm_dir, shards,
            "--only-ckpt", os.path.basename(a.ckpt),
            "--pair-hashes", os.path.join(a.out, "pair_hashes.txt")]
    if a.anchor:
        hcmd += ["--anchor-ckpt", os.path.basename(a.anchor)]
    hs = run(hcmd, a.out, "harvest", cwd=TS)
    hstats = json.loads([l for l in hs.splitlines() if l.startswith("{")][-1])
    if not hstats.get("rows"):
        fail(a.out, "harvest", "zero on-policy rows: " + json.dumps(hstats))

    run([PY, os.path.join(TS, "validate_shards.py"), shards, "--jobs", "2"],
        a.out, "validate", cwd=TS)

    # Encode HERE, on the box that generated the rows: the trainer is a single
    # box on the critical path and the gen fleet is idle by now. validate runs
    # on the jsonl first -- tensors cannot be validated, and a bad row must be
    # caught as a row.
    tshards = os.path.join(a.out, "tshards")
    ts_out = run([PY, os.path.join(TS, "tensorize_shards.py"), shards, tshards,
                  "--jobs", str(a.encode_jobs)], a.out, "tensorize", cwd=TS)
    tstats = json.loads([l for l in ts_out.splitlines() if l.startswith("{")][-1])

    run([PY, os.path.join(TS, "train.py"), "--rl", "--init", a.ckpt,
         "--shards", tshards, "--out", run_dir, "--threads", str(a.threads),
         "--num-workers", str(a.encode_jobs), "--device", "cpu"]
        + (["--rl-lr", str(a.rl_lr)] if a.rl_lr else []),
        a.out, "train", cwd=TS)

    new_ckpt = os.path.join(a.out, name)
    shutil.copyfile(os.path.join(run_dir, "ckpt.pt"), new_ckpt)
    with open(os.path.join(run_dir, "metrics.json")) as f:
        m = json.load(f)
    m.update({"games_ok": games_ok, "games_failed": games_failed,
              "gen_batches": batches, "harvest": hstats, "tensorize": tstats,
              "ckpt_in": a.ckpt, "ckpt_out": new_ckpt,
              "temperature": a.temp, "iter_wall_s": round(time.time() - t0, 1)})
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    kb = sum(os.path.getsize(os.path.join(d, f))
             for d, _, fs in os.walk(farm_dir) for f in fs) / 1e6
    print("\nGAMES KEPT (conformance corpus): {} ({:.1f} MB)".format(farm_dir, kb))
    print("ITERATION OK -> {}".format(new_ckpt))
    print("METRICS " + json.dumps({k: v for k, v in m.items()
                                   if k not in ("gen_batches", "harvest")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
