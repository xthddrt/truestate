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
FP_PY = os.environ.get("FARM_FP_PYTHON",
                       "/Users/sallyliu/pokemon-fast-bot/foul-play/.venv/bin/python")


def play(lane, game_id, out_dir, port, net, side, ms, worlds, net_b=None,
         timeout_s=600, nn=None, nn_b=None):
    """One game. Returns (winner_side, ok) where winner_side is 'net'/'v6'/None.

    `net_b` makes the game net-vs-net against a second checkpoint instead of
    against the v6 search bot -- the anchor duel the RL loop scores every
    iteration with (RL_LOOP_SPEC.md). Both sides stay at argmax: temperature is
    a generation-time tool, and an eval that sampled would measure the noise.

    `nn` / `nn_b` are the analogous pair for VALUENET .bin weights, which is what
    a champion-promotion duel compares (v7 candidate vs v6 champion). They are
    independent of net/net_b: a duel may vary the .bin, the .pt, or both. "net"
    in the result therefore means "arm A" -- the side carrying `nn`/`net` -- and
    "v6" means "arm B".
    """
    env = dict(
        os.environ,
        FARM_NET_SIDE=side,
        FARM_SEARCH_MS=str(ms),
        FARM_WORLDS=str(worlds),
    )
    env.pop("FARM_TS_TEMP", None)
    # A pure .bin-vs-.bin duel has no truestate net on either side; passing
    # FARM_TRUESTATE_NET=None would be a TypeError in the env dict, and passing
    # "" would make lane.py add `--truestate-net ''`.
    if net:
        env["FARM_TRUESTATE_NET"] = net
    else:
        env.pop("FARM_TRUESTATE_NET", None)
    if net_b:
        env["FARM_TS_NET_B"] = net_b
    else:
        env.pop("FARM_TS_NET_B", None)
    if nn:
        env["FARM_NN_WEIGHTS"] = nn
    if nn_b:
        env["FARM_NN_WEIGHTS_B"] = nn_b
    else:
        env.pop("FARM_NN_WEIGHTS_B", None)
    try:
        out = subprocess.run(
            # explicit: lane.py's default is 180 s, sized for net-only games.
            # A duel can run the search bot at 500 ms x 4 worlds, where a long
            # game legitimately exceeds that, and a truncated game is a LOST
            # game -- it would read as an Elo loss for whichever side was slower.
            [FP_PY, LANE, "--lane", str(lane), "--game-id", game_id,
             "--out", out_dir, "--port", str(port),
             "--timeout-s", str(timeout_s)],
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
    # No longer required: a valuenet promotion duel (--nn/--nn-b) has no
    # truestate checkpoint on either side.
    ap.add_argument("--net", default=None)
    ap.add_argument("--net-b", default=None,
                    help="second checkpoint for the OTHER side; makes the duel "
                         "net-vs-net (anchor duel) instead of net vs v6 search")
    ap.add_argument("--nn", default=None,
                    help="valuenet .bin for arm A (default: lane.py's champion)")
    ap.add_argument("--nn-b", default=None,
                    help="valuenet .bin for arm B; set it to duel two DIFFERENT "
                         "valuenets. Each side loads its own <stem>.constants.json.")
    ap.add_argument("--ms", type=int, default=500)
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--timeout-s", type=int, default=600)
    ap.add_argument("--port", type=int, default=8125)
    ap.add_argument("--out", default="/tmp/duel_games")
    a = ap.parse_args()

    if not a.net and not a.nn:
        ap.error("give --net (truestate duel) or --nn (valuenet duel), or both")
    # Two identical .bin paths would duel a net against itself and report ~50%,
    # which reads as "no improvement" rather than as the configuration error it
    # is. sprt_bootstrap.sh guards the same way. DUEL_ALLOW_SELF=1 is the smoke
    # test, where a self-duel IS the point (it must land on 50%).
    if (a.nn and a.nn_b and os.path.realpath(a.nn) == os.path.realpath(a.nn_b)
            and os.environ.get("DUEL_ALLOW_SELF") != "1"):
        ap.error("--nn and --nn-b are the same file -- that is a self-duel. "
                 "Set DUEL_ALLOW_SELF=1 if you meant it (smoke test).")

    os.makedirs(a.out, exist_ok=True)
    # each pair is two games: net on side a, then net on side b
    jobs = []
    for i in range(a.pairs):
        jobs.append((i, "a", f"duel{i:04d}a"))
        jobs.append((i, "b", f"duel{i:04d}b"))

    arm_a = os.path.basename(a.nn or a.net or "champion")
    arm_b = os.path.basename(a.nn_b or a.net_b or a.nn or "v6")
    print(f"duel: {a.pairs} pairs = {len(jobs)} games | A={arm_a} vs B={arm_b} "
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
        return side, play(lane, gid, a.out, a.port, a.net, side, a.ms, a.worlds,
                          net_b=a.net_b, timeout_s=a.timeout_s,
                          nn=a.nn, nn_b=a.nn_b)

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
    print(f"  A ({arm_a}) wins : {res['net']}")
    print(f"  B ({arm_b}) wins : {res['v6']}")
    print(f"  A score         : {sc:.4f}")
    print(f"  Elo difference  : {d:+.1f}  95% CI [{lo:+.1f}, {hi:+.1f}]")
    print(f"  significant?    : {'YES' if (lo > 0 or hi < 0) else 'NO — interval spans 0'}")
    print(f"  net as p1 (side a): {by_side['a']['net']}-{by_side['a']['v6']}")
    print(f"  net as p2 (side b): {by_side['b']['net']}-{by_side['b']['v6']}")
    json.dump({"n": n, "net": res["net"], "v6": res["v6"], "failed": res["failed"],
               "score": sc, "elo": d, "ci": [lo, hi], "by_side": by_side,
               "net_ckpt": arm_a, "opponent": arm_b,
               "ms": a.ms, "worlds": a.worlds, "pairs": a.pairs},
              open(os.path.join(a.out, "duel_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
