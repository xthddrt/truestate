"""Elo duel: the true-state net vs the v6 search bot.

PAIRED games. Each pair plays the same matchup twice with the net on opposite
sides, because p1 moves first on turn 1 and the lead alone is worth Elo -- an
unpaired sample would measure side bias as if it were skill. Random battles
also reroll teams per game, so pairing does not equalise teams; it equalises
SIDES, and the team variance is what the sample size has to absorb.

  python duel.py --pairs 100 --net <ckpt.pt> --ms 500 --worlds 4 --lanes 2

Reports the net's score, the Elo difference with a 95% interval, and -- the
number that actually decides anything -- whether that interval excludes zero.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.join(HERE, "farm", "lane.py")
FP_PY = "/Users/sallyliu/pokemon-fast-bot/foul-play/.venv/bin/python"


def play(lane, game_id, out_dir, port, net, side, ms, worlds):
    """One game. Returns (winner_side, ok) where winner_side is 'net'/'v6'/None."""
    env = dict(
        os.environ,
        FARM_TRUESTATE_NET=net,
        FARM_NET_SIDE=side,
        FARM_SEARCH_MS=str(ms),
        FARM_WORLDS=str(worlds),
    )
    try:
        out = subprocess.run(
            [FP_PY, LANE, "--lane", str(lane), "--game-id", game_id,
             "--out", out_dir, "--port", str(port)],
            capture_output=True, text=True, timeout=1200, env=env, cwd=HERE,
        )
        rec = json.loads(out.stdout.strip().splitlines()[-1])
    except Exception as e:
        print(f"  [{game_id}] failed: {e!r}", flush=True)
        return None, False
    if not rec.get("ok") or not rec.get("winner"):
        return None, False
    # side "a" is the challenger and Showdown makes the challenger p1
    net_pid = "p1" if side == "a" else "p2"
    return ("net" if rec["winner"] == net_pid else "v6"), True


def elo(score, n):
    """Elo difference implied by a score, plus a 95% interval.

    The interval is the normal approximation on the score, mapped through the
    same logistic -- a point estimate without it is meaningless at n=200,
    where the standard error is still ~35 Elo.
    """
    if n == 0:
        return 0.0, 0.0, 0.0
    s = min(max(score, 1e-9), 1 - 1e-9)
    d = -400.0 * math.log10(1.0 / s - 1.0)
    se = math.sqrt(max(s * (1 - s) / n, 1e-12))
    lo_s = min(max(s - 1.96 * se, 1e-9), 1 - 1e-9)
    hi_s = min(max(s + 1.96 * se, 1e-9), 1 - 1e-9)
    return (d,
            -400.0 * math.log10(1.0 / lo_s - 1.0),
            -400.0 * math.log10(1.0 / hi_s - 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--net", required=True)
    ap.add_argument("--ms", type=int, default=500)
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--port", type=int, default=8125)
    ap.add_argument("--out", default="/tmp/duel_games")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    # each pair is two games: net on side a, then net on side b
    jobs = []
    for i in range(a.pairs):
        jobs.append((i, "a", f"duel{i:04d}a"))
        jobs.append((i, "b", f"duel{i:04d}b"))

    print(f"duel: {a.pairs} pairs = {len(jobs)} games | net vs v6 "
          f"@ {a.ms}ms x {a.worlds} worlds | {a.lanes} lanes", flush=True)
    t0 = time.time()
    res = {"net": 0, "v6": 0, "failed": 0}
    by_side = {"a": {"net": 0, "v6": 0}, "b": {"net": 0, "v6": 0}}
    done = 0

    def run(job):
        pos, (idx, side, gid) = job
        # Lane number by JOB POSITION, not pair index. Keying on the pair made a
        # pair's two games claim the same lane, and since they can run
        # concurrently both bots tried to log in as lane90a/lane90b -- Showdown
        # answered `|nametaken|` and the game died before turn 1.
        lane = 90 + (pos % a.lanes)
        return side, play(lane, gid, a.out, a.port, a.net, side, a.ms, a.worlds)

    with ThreadPoolExecutor(max_workers=a.lanes) as ex:
        for side, (winner, ok) in ex.map(run, list(enumerate(jobs))):
            done += 1
            if not ok or winner is None:
                res["failed"] += 1
            else:
                res[winner] += 1
                by_side[side][winner] += 1
            if done % 10 == 0 or done == len(jobs):
                n = res["net"] + res["v6"]
                sc = res["net"] / n if n else 0.0
                d, lo, hi = elo(sc, n)
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} games | net {res['net']}-{res['v6']} "
                      f"({sc:.3f}) | Elo {d:+.0f} [{lo:+.0f},{hi:+.0f}] | "
                      f"{el/60:.0f}m elapsed, {res['failed']} failed", flush=True)

    n = res["net"] + res["v6"]
    sc = res["net"] / n if n else 0.0
    d, lo, hi = elo(sc, n)
    print("\n=== RESULT")
    print(f"  games completed : {n} ({res['failed']} failed)")
    print(f"  net wins        : {res['net']}")
    print(f"  v6 wins         : {res['v6']}")
    print(f"  net score       : {sc:.4f}")
    print(f"  Elo difference  : {d:+.1f}  95% CI [{lo:+.1f}, {hi:+.1f}]")
    print(f"  significant?    : {'YES' if (lo > 0 or hi < 0) else 'NO — interval spans 0'}")
    print(f"  net as p1 (side a): {by_side['a']['net']}-{by_side['a']['v6']}")
    print(f"  net as p2 (side b): {by_side['b']['net']}-{by_side['b']['v6']}")
    json.dump({"n": n, "net": res["net"], "v6": res["v6"], "failed": res["failed"],
               "score": sc, "elo": d, "ci": [lo, hi], "by_side": by_side},
              open(os.path.join(a.out, "duel_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
