#!/usr/bin/env python3
"""Run N game lanes in parallel against a local Showdown server, each
looping games continuously, until --games finished games exist.

Outputs, under --out:
    manifest.jsonl        one line per FINISHED game
                          {game_id, winner, turns, duration_s, ...}
    <game_id>.teams.json  both sides' revealed teams
    <game_id>.p{1,2}.log.gz
    failures.jsonl        one line per crashed/timed-out game attempt

The server itself is NOT started here -- see server.sh / canary.sh.
"""

import argparse
import json
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane as lane_mod  # noqa: E402


class Farm:
    def __init__(self, args):
        self.a = args
        self.lock = threading.Lock()
        self.done = 0
        self.in_flight = 0
        self.attempts = 0
        self.records = []
        self.failures = []
        self.crashed_lanes = {}
        self.t0 = time.time()
        self.run_id = time.strftime("%Y%m%dT%H%M%S")
        os.makedirs(args.out, exist_ok=True)
        self.manifest = open(os.path.join(args.out, "manifest.jsonl"), "a")
        self.failfile = open(os.path.join(args.out, "failures.jsonl"), "a")
        self.emit_ok = (
            lane_mod.emit_flag_supported() if args.emit_rows_dir else False
        )
        if args.emit_rows_dir and not self.emit_ok:
            print("WARN: foul-play does not support {} yet -- stripping it"
                  .format(lane_mod.EMIT_FLAG), flush=True)

    def _claim(self):
        """Reserve a slot. Failed attempts do not consume the game budget,
        so a crashed lane costs time but never short-changes --games; an
        attempt ceiling stops a systematically broken farm from spinning."""
        with self.lock:
            if self.done + self.in_flight >= self.a.games:
                return None
            if self.attempts >= self.a.games * self.a.max_attempt_factor + 4:
                return None
            self.in_flight += 1
            self.attempts += 1
            return self.attempts

    def worker(self, lane_id):
        while True:
            seq = self._claim()
            if seq is None:
                return
            gid = "{}-l{}-{:06d}".format(self.run_id, lane_id, seq)
            try:
                rec = lane_mod.play_game(
                    lane_id, gid, self.a.out, port=self.a.port,
                    fmt=self.a.format, emit_root=self.a.emit_rows_dir,
                    timeout_s=self.a.timeout_s, log_level=self.a.log_level,
                    keep_sampled=self.a.keep_sampled, emit_ok=self.emit_ok,
                )
            except Exception as e:  # a lane must never take the farm down
                rec = {"game_id": gid, "lane": lane_id, "ok": False,
                       "error": "exception: {!r}".format(e)}
            with self.lock:
                self.in_flight -= 1
                if rec.get("ok"):
                    self.records.append(rec)
                    self.manifest.write(json.dumps(rec) + "\n")
                    self.manifest.flush()
                    self.done += 1
                    el = time.time() - self.t0
                    print("[{:5.0f}s] {}/{} games  lane{} {} turns={} {:.1f}s"
                          .format(el, self.done, self.a.games, lane_id,
                                  rec["winner"], rec["turns"], rec["duration_s"]),
                          flush=True)
                else:
                    self.failures.append(rec)
                    self.crashed_lanes[lane_id] = \
                        self.crashed_lanes.get(lane_id, 0) + 1
                    self.failfile.write(json.dumps(rec) + "\n")
                    self.failfile.flush()
                    print("[FAIL] lane{} {}: {}".format(
                        lane_id, gid, rec.get("error")), flush=True)

    def run(self):
        threads = [threading.Thread(target=self.worker, args=(i + 1,), daemon=True)
                   for i in range(self.a.lanes)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.manifest.close()
        self.failfile.close()
        return self.summary()

    def summary(self):
        wall = time.time() - self.t0
        n = len(self.records)
        durs = [r["duration_s"] for r in self.records]
        turns = [r["turns"] for r in self.records]
        boots = [r.get("boot_s", 0) for r in self.records]
        per_lane_rate = (
            (n / self.a.lanes) / (wall / 3600.0) if wall > 0 and n else 0.0
        )
        s = {
            "games_finished": n,
            "games_failed": len(self.failures),
            "lanes": self.a.lanes,
            "wall_s": round(wall, 1),
            "games_per_hour_per_lane": round(per_lane_rate, 1),
            "games_per_hour_total": round(per_lane_rate * self.a.lanes, 1),
            "mean_turns": round(statistics.mean(turns), 1) if turns else None,
            "mean_duration_s": round(statistics.mean(durs), 1) if durs else None,
            "median_duration_s": round(statistics.median(durs), 1) if durs else None,
            "mean_boot_s": round(statistics.mean(boots), 1) if boots else None,
            "p1_wins": sum(1 for r in self.records if r["winner"] == "p1"),
            "p2_wins": sum(1 for r in self.records if r["winner"] == "p2"),
            "crashed_lanes": self.crashed_lanes or {},
        }
        print("\n===== FARM SUMMARY =====")
        for k, v in s.items():
            print("{:26s} {}".format(k, v))
        print("SUMMARY_JSON " + json.dumps(s))
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=3,
                    help="parallel game lanes (2 foul-play procs each); "
                         "3 is the local default, raise it on cloud boxes")
    ap.add_argument("--games", type=int, default=1000000,
                    help="total finished games to produce")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--format", default="gen9randombattle")
    ap.add_argument("--emit-rows-dir", default=None,
                    help="passed through to foul-play as "
                         + lane_mod.EMIT_FLAG + "; stripped if unsupported")
    # 180, not 900/300: successful games have p90 = 45.8 s (and net-only RL
    # games are faster still -- no search), so a high ceiling only ever
    # protected zombie lanes. See POSTMORTEM_RUN1.md.
    ap.add_argument("--timeout-s", type=int, default=180)
    # DEBUG, not INFO: the conformance checker replays the `|`-prefixed PS
    # protocol frames, which foul-play only emits at DEBUG. run_farm.py forwards
    # this to every lane, so an INFO default here silently overrides lane.py's
    # and makes the whole corpus unusable for correctness sweeps (run 1: all
    # 449,899 games).
    ap.add_argument("--log-level", default="DEBUG",
                    help="foul-play stdout level; INFO is the minimum that "
                         "carries 'Turn:' and 'Winner:' lines")
    ap.add_argument("--keep-sampled", action="store_true")
    ap.add_argument("--max-attempt-factor", type=float, default=2.0,
                    help="ceiling on total attempts = games x this + 4")
    args = ap.parse_args()
    s = Farm(args).run()
    return 0 if s["games_finished"] >= args.games else 1


if __name__ == "__main__":
    sys.exit(main())
