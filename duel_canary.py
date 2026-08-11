"""Duel canary: run games until N CONSECUTIVE clean ones, then allow the real run.

A duel that "completes" is not the same as a duel that is VALID. The first
canary looked fine at the summary level and was hiding a username collision
that killed a quarter of the games before turn 1. So each game is validated
individually here, and any failure resets the streak to zero -- five in a row
is evidence the harness is stable, one in five is not.

Per game, ALL of these must hold:
  * the lane reports ok=true with a winner
  * the net actually chose moves, ON THE SIDE IT WAS ASSIGNED
  * the net never fell back to the search ("truestate net failed")
  * Showdown never rejected a choice (nametaken / unavailable / invalid)
  * the opposing side made NO net decisions (proves the sides are isolated)

  python duel_canary.py --need 5 --ms 100 --worlds 2 --net <ckpt.pt>
"""

import argparse
import gzip
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.join(HERE, "farm", "lane.py")
FP_PY = "/Users/sallyliu/pokemon-fast-bot/foul-play/.venv/bin/python"

BAD_MARKERS = ("nametaken", "unavailable", "invalid choice",
               "truestate net failed", "|error|")


def _read(path):
    try:
        if path.endswith(".gz"):
            with gzip.open(path, "rt", errors="replace") as f:
                return f.read()
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def validate(out_dir, gid, side, rec):
    """-> list of problems (empty == clean)."""
    bad = []
    if not rec or not rec.get("ok"):
        bad.append("lane reported ok=false")
    if not (rec or {}).get("winner"):
        bad.append("no winner recorded")

    p1 = _read(os.path.join(out_dir, f"{gid}.p1.log.gz")) or \
        _read(os.path.join(out_dir, f"{gid}.p1.log"))
    p2 = _read(os.path.join(out_dir, f"{gid}.p2.log.gz")) or \
        _read(os.path.join(out_dir, f"{gid}.p2.log"))
    if not p1 or not p2:
        bad.append("missing side logs")
        return bad

    net_log, opp_log = (p1, p2) if side == "a" else (p2, p1)
    n_net = net_log.count("truestate net chose")
    n_opp = opp_log.count("truestate net chose")
    if n_net == 0:
        bad.append("net made NO decisions on its own side")
    if n_opp > 0:
        bad.append(f"net leaked onto the opponent side ({n_opp} decisions)")
    for m in BAD_MARKERS:
        if m in net_log.lower() or m in opp_log.lower():
            bad.append(f"marker seen: {m}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--need", type=int, default=5, help="consecutive clean games required")
    ap.add_argument("--max", type=int, default=25, help="give up after this many attempts")
    ap.add_argument("--net", required=True)
    ap.add_argument("--ms", type=int, default=100)
    ap.add_argument("--worlds", type=int, default=2)
    ap.add_argument("--port", type=int, default=8125)
    ap.add_argument("--out", default="/tmp/duel_canary_run")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print(f"canary: need {a.need} consecutive clean | v6 @ {a.ms}ms x {a.worlds} "
          f"worlds vs net | max {a.max} attempts", flush=True)
    streak = 0
    tally = {"net": 0, "v6": 0}
    for i in range(a.max):
        side = "a" if i % 2 == 0 else "b"      # alternate so both are exercised
        gid = f"canary{i:03d}{side}"
        env = dict(os.environ, FARM_TRUESTATE_NET=a.net, FARM_NET_SIDE=side,
                   FARM_SEARCH_MS=str(a.ms), FARM_WORLDS=str(a.worlds))
        t0 = time.time()
        rec = None
        try:
            out = subprocess.run(
                [FP_PY, LANE, "--lane", "97", "--game-id", gid,
                 "--out", a.out, "--port", str(a.port)],
                capture_output=True, text=True, timeout=900, env=env, cwd=HERE)
            rec = json.loads(out.stdout.strip().splitlines()[-1])
        except Exception as e:
            print(f"  game {i+1} [{side}]: LAUNCH FAILED {e!r}", flush=True)

        problems = validate(a.out, gid, side, rec)
        dt = time.time() - t0
        if problems:
            streak = 0
            print(f"  game {i+1} [{side}]: DIRTY ({dt:.0f}s) -> " +
                  "; ".join(problems) + "  [streak reset to 0]", flush=True)
        else:
            streak += 1
            net_pid = "p1" if side == "a" else "p2"
            w = "net" if rec["winner"] == net_pid else "v6"
            tally[w] += 1
            print(f"  game {i+1} [{side}]: clean ({dt:.0f}s, {rec['turns']} turns, "
                  f"{w} won)  [streak {streak}/{a.need}]", flush=True)
        if streak >= a.need:
            print(f"\nCANARY PASSED: {a.need} consecutive clean games "
                  f"(net {tally['net']}-{tally['v6']} over the clean ones)", flush=True)
            return 0
    print(f"\nCANARY FAILED: never reached {a.need} in a row within {a.max} attempts",
          flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
