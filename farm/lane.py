#!/usr/bin/env python3
"""ONE game lane: two foul-play processes play exactly one game against
each other on a local --no-security Showdown server.

lane<N>a runs `challenge_user` (Showdown makes the challenger p1),
lane<N>b runs `accept_challenge`. Both use the champion config at the
50ms / 1-world TEACHER settings.

Usable as a CLI (one game) or imported by run_farm.py (`play_game`).

Per game it produces, under --out:
    <game_id>.teams.json   {"p1": {"user":..., "team":[...]}, "p2": {...}}
    <game_id>.p1.log.gz    raw foul-play stdout for lane<N>a
    <game_id>.p2.log.gz    raw foul-play stdout for lane<N>b
and returns a manifest dict {game_id, winner, turns, duration_s, ...}.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

FP_DIR = os.environ.get("FARM_FP_DIR", "/Users/sallyliu/pokemon-fast-bot/foul-play")
FP_PY = os.environ.get("FARM_FP_PYTHON", os.path.join(FP_DIR, ".venv/bin/python"))
NN_WEIGHTS = os.environ.get(
    "FARM_NN_WEIGHTS",
    "/Users/sallyliu/pokemon-fast-bot/valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin",
)
# The OTHER side's valuenet .bin. Unset -> both sides run FARM_NN_WEIGHTS, which
# is every farm/teacher game and a self-duel. Set -> the two sides run DIFFERENT
# nets, which is the only way to ask "is this net stronger?" on a real Showdown
# server. Before this existed, lane.py hardwired one `--nn-weights` for both
# processes, so a valuenet-vs-valuenet duel was not expressible at all: the only
# per-side knob was `--truestate-net`, a .pt policy net, not a .bin.
# Each net's `<stem>.constants.json` is applied by foul-play/config.py PER
# PROCESS, so the two sides get their own calibrated constants automatically --
# assert the `NN CONSTANTS: from <stem>.constants.json` line in each side's log.
NN_WEIGHTS_B = os.environ.get("FARM_NN_WEIGHTS_B") or None
EMIT_FLAG = "--emit-infostate-rows"

# champion config. Defaults are the 50ms / 1-world TEACHER settings used to
# generate training data; FARM_SEARCH_MS / FARM_WORLDS raise them for duels
# (an Elo duel wants the champion at real strength, not teacher strength).
_MS = os.environ.get("FARM_SEARCH_MS", "50")
_WORLDS = os.environ.get("FARM_WORLDS", "1")
TEACHER_ARGS = [
    "--search-time-ms", _MS,
    "--first-turn-search-time-ms", _MS,
    "--search-parallelism", _WORLDS,
    "--search-pool-workers", _WORLDS,
    "--selection-argmax-only",
    "--tera-gate-per-mon", "0.001",
    "--tera-gate-visit-frac", "0.3333",
]

_TURN_RE = re.compile(r"^INFO\s+Turn:\s+(\d+)\s*$")
_WINNER_RE = re.compile(r"^INFO\s+Winner:\s+(\S+)\s*$")
_BATTLETAG_RE = re.compile(r"(battle-[a-z0-9]+-\d+)")

_emit_supported_cache = {}


def emit_flag_supported(fp_python=FP_PY, fp_dir=FP_DIR):
    """Does this foul-play checkout know --emit-infostate-rows yet?

    The flag is another agent's deliverable. We pass it through blindly when
    it exists and strip it when it does not, instead of crashing every lane.
    """
    key = (fp_python, fp_dir)
    if key not in _emit_supported_cache:
        try:
            out = subprocess.run(
                [fp_python, "run.py", "--help"],
                cwd=fp_dir, capture_output=True, text=True, timeout=180,
            )
            _emit_supported_cache[key] = EMIT_FLAG in (out.stdout + out.stderr)
        except Exception:
            _emit_supported_cache[key] = False
    return _emit_supported_cache[key]


def parse_team_export(text):
    """Showdown export format (fp/team_dump.py) -> list of per-mon dicts."""
    mons = []
    for block in [b for b in text.strip().split("\n\n") if b.strip()]:
        lines = [ln.strip() for ln in block.strip().split("\n") if ln.strip()]
        mon = {"moves": [], "gender": None, "item": None, "shiny": False,
               "level": None, "ability": None, "tera_type": None, "evs": None,
               "nature": None}
        head = lines[0]
        if " @ " in head:
            head, mon["item"] = head.split(" @ ", 1)
        m = re.match(r"^(.*?)\s+\(([MF])\)$", head.strip())
        if m:
            head, mon["gender"] = m.group(1), m.group(2)
        mon["species"] = head.strip()
        for ln in lines[1:]:
            if ln.startswith("- "):
                mon["moves"].append(ln[2:].strip())
            elif ln.startswith("Ability: "):
                mon["ability"] = ln[len("Ability: "):]
            elif ln.startswith("Level: "):
                mon["level"] = int(ln[len("Level: "):])
            elif ln.startswith("Tera Type: "):
                mon["tera_type"] = ln[len("Tera Type: "):]
            elif ln.startswith("Shiny: "):
                mon["shiny"] = ln[len("Shiny: "):].lower().startswith("y")
            elif ln.startswith("EVs: "):
                evs = {}
                for part in ln[len("EVs: "):].split(" / "):
                    v, k = part.split(" ", 1)
                    evs[k.lower()] = int(v)
                mon["evs"] = evs
            elif ln.endswith(" Nature"):
                mon["nature"] = ln[: -len(" Nature")]
        mons.append(mon)
    return mons


def _scan_log(path):
    turns, winner, battle_tag = 0, None, None
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                m = _TURN_RE.match(line)
                if m:
                    turns = max(turns, int(m.group(1)))
                    continue
                m = _WINNER_RE.match(line)
                if m:
                    winner = m.group(1)
                    continue
                if battle_tag is None and "Dumped team to " in line:
                    m = _BATTLETAG_RE.search(line)
                    if m:
                        battle_tag = m.group(1)
    except OSError:
        pass
    return turns, winner, battle_tag


def side_nets():
    """-> (checkpoint for the challenger/p1, checkpoint for the acceptor/p2).

    FARM_TRUESTATE_NET is "our" net and FARM_NET_SIDE picks which side it plays
    ("a" = challenger/p1, default). Alternating that across paired games is what
    removes side and lead bias -- p1 moves first on turn 1 and that alone is
    worth Elo. FARM_TS_NET_B is the OTHER side's net; setting it is what makes a
    game net-vs-net with two DIFFERENT checkpoints (RL generation plays the
    current policy against a sampled opponent from the pool). Leave it unset and
    the other side is the v6 search bot exactly as before.
    """
    net = os.environ.get("FARM_TRUESTATE_NET")
    other = os.environ.get("FARM_TS_NET_B")
    if os.environ.get("FARM_NET_SIDE", "a").lower() == "a":
        return net, other
    return other, net


def side_weights():
    """-> (valuenet .bin for the challenger/p1, .bin for the acceptor/p2).

    Same FARM_NET_SIDE convention as side_nets(): FARM_NN_WEIGHTS is arm "A" and
    FARM_NN_WEIGHTS_B is arm "B", and FARM_NET_SIDE flips which one plays p1 so a
    PAIR of games can put each arm on each side. p1 moves first on turn 1 and
    that lead alone is worth Elo, so an unmirrored sample measures side bias as
    if it were net strength.

    FARM_NN_WEIGHTS_B unset -> both sides get FARM_NN_WEIGHTS (farm games and
    self-duels), which is exactly the previous behaviour.

    Read at CALL time, not import time, exactly like side_nets(): a driver that
    imports lane.py and alternates sides in-process (run_farm.py does import it)
    would otherwise keep whatever the env held at import and silently duel the
    same net on both sides -- a ~50% result that reads as "no improvement"
    rather than as the wiring bug it is.
    """
    a = os.environ.get("FARM_NN_WEIGHTS") or NN_WEIGHTS
    b = os.environ.get("FARM_NN_WEIGHTS_B") or None
    if not b:
        return a, a
    if os.environ.get("FARM_NET_SIDE", "a").lower() == "a":
        return a, b
    return b, a


def _bot_cmd(username, mode, out_log, fmt, ws_uri, dump_dir, emit_dir,
             opponent=None, log_level="DEBUG", emit_ok=None):
    cmd = [
        FP_PY, "run.py",
        "--websocket-uri", ws_uri,
        "--ps-username", username,
        "--bot-mode", mode,
        "--pokemon-format", fmt,
        "--run-count", "1",
        "--dump-team-dir", dump_dir,
        "--log-level", log_level,
    ] + TEACHER_ARGS
    # per-side .bin, so the two processes can run DIFFERENT valuenets
    cmd += ["--nn-weights",
            side_weights()[0 if mode == "challenge_user" else 1]]
    if opponent:
        cmd += ["--user-to-challenge", opponent]
    if emit_dir:
        if emit_ok is None:
            emit_ok = emit_flag_supported()
        if emit_ok:
            cmd += [EMIT_FLAG, emit_dir]
    ck = side_nets()[0 if mode == "challenge_user" else 1]
    if ck:
        cmd += ["--truestate-net", ck]
        temp = os.environ.get("FARM_TS_TEMP")
        if temp:
            cmd += ["--truestate-temperature", temp]
    return cmd


def _gzip_move(src, dst_gz):
    try:
        with open(src, "rb") as fi, gzip.open(dst_gz, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
        os.remove(src)
    except OSError:
        pass


def play_game(lane, game_id, out_dir, port=8000, fmt="gen9randombattle",
              emit_root=None, timeout_s=180, log_level="DEBUG",
              keep_sampled=False, emit_ok=None):
    """Play exactly one game. Returns a manifest dict."""
    os.makedirs(out_dir, exist_ok=True)
    ws_uri = "ws://localhost:{}/showdown/websocket".format(port)
    # Usernames are unique PER ATTEMPT, not per lane. Reusing `lane<N>a` across
    # attempts poisons the lane permanently: when an attempt is SIGKILLed (a
    # timeout, a drain), the PS server keeps that user in its now-dead battle,
    # and the next login with the same name is auto-rejoined to it
    # (`|updatesearch|{"games":{"battle-...":...}}`), never gets a request it can
    # answer, and forfeits at turn 1 on inactivity -- forever.
    # Measured: C3 local 1 ok / 6 timeouts on a poisoned lane; C4a rung 64
    # 11 of 18 timeouts at turn 1; C4b box1 group g0 22 ok then 15 timeouts,
    # 14 at turn 1, stalling the whole box because a batch waits for every
    # group. A fresh id per attempt cannot collide with a dead battle.
    tag = hashlib.md5(str(game_id).encode()).hexdigest()[:6]
    ua, ub = "l{}a{}".format(lane, tag), "l{}b{}".format(lane, tag)
    work = os.path.join(out_dir, ".work", game_id)
    dump_dir = os.path.join(work, "teams")
    os.makedirs(dump_dir, exist_ok=True)
    log_a, log_b = os.path.join(work, "p1.log"), os.path.join(work, "p2.log")

    if emit_ok is None:
        emit_ok = emit_flag_supported() if emit_root else False
    emit_a = emit_b = None
    if emit_root and emit_ok:
        emit_a = os.path.join(emit_root, game_id, "p1")
        emit_b = os.path.join(emit_root, game_id, "p2")
        os.makedirs(emit_a, exist_ok=True)
        os.makedirs(emit_b, exist_ok=True)

    # FP_LOCAL_LOGIN: authenticate against the local --no-security server
    # (empty assertion) instead of play.pokemonshowdown.com. The farm's games
    # are wholly local, but every bot used to POST to the public login service;
    # at 65 boxes that was ~360 req/s, drew Cloudflare 520s, and failed 19.9%
    # of logins. See truestate/farm/POSTMORTEM_RUN1.md.
    env_a = dict(os.environ, FP_LOG_SUBDIR="farm_{}_a".format(lane),
                 FP_LOCAL_LOGIN="1")
    env_b = dict(os.environ, FP_LOG_SUBDIR="farm_{}_b".format(lane),
                 FP_LOCAL_LOGIN="1")
    # PER-ARM env (Sally 2026-08-22, oppmodel duel): FARM_ENV_A / FARM_ENV_B
    # hold comma-separated K=V pairs applied to the bot playing that ARM.
    # Follows the arm through FARM_NET_SIDE flips (env_a here is the
    # CHALLENGER slot, which carries arm A only when FARM_NET_SIDE=a), so a
    # mirrored pair keeps the config attached to the same arm on both sides.
    def _arm_env(is_challenger):
        a_first = os.environ.get("FARM_NET_SIDE", "a").lower() == "a"
        arm = "A" if (is_challenger == a_first) else "B"
        out = {}
        for kv in (os.environ.get("FARM_ENV_" + arm) or "").split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                out[k.strip()] = v
        return out
    env_a.update(_arm_env(True))
    env_b.update(_arm_env(False))

    t0 = time.time()
    fa = open(log_a, "w")
    fb = open(log_b, "w")
    pb = subprocess.Popen(
        _bot_cmd(ub, "accept_challenge", log_b, fmt, ws_uri, dump_dir, emit_b,
                 log_level=log_level, emit_ok=emit_ok),
        cwd=FP_DIR, stdout=fb, stderr=subprocess.STDOUT, env=env_b,
        start_new_session=True,
    )

    # the challenger must not fire before the acceptor is connected and
    # listening, or Showdown drops the challenge PM on an offline user
    ready, deadline = False, time.time() + 120
    while time.time() < deadline:
        if pb.poll() is not None:
            break
        try:
            with open(log_b, "r", errors="replace") as f:
                if "Waiting for a" in f.read():
                    ready = True
                    break
        except OSError:
            pass
        time.sleep(0.25)

    boot_s = time.time() - t0
    pa = None
    if ready:
        pa = subprocess.Popen(
            _bot_cmd(ua, "challenge_user", log_a, fmt, ws_uri, dump_dir, emit_a,
                     opponent=ub, log_level=log_level, emit_ok=emit_ok),
            cwd=FP_DIR, stdout=fa, stderr=subprocess.STDOUT, env=env_a,
            start_new_session=True,
        )

    # Poll both sides instead of waiting on them in sequence. The old form
    # waited out the FULL timeout on the acceptor whenever the challenger died
    # early: the acceptor sits in "Waiting for a challenge" forever, because the
    # challenge it is waiting for died with its partner. In run 1 that turned
    # every transient login failure into a 900 s dead lane and consumed 62% of
    # all fleet lane-time (truestate/farm/POSTMORTEM_RUN1.md). A pre-battle
    # death of EITHER side now kills the pair within ~0.5 s.
    timed_out = False
    end = time.time() + timeout_s
    procs = [x for x in (pa, pb) if x is not None]
    battle_started = False
    while procs:
        alive = [p for p in procs if p.poll() is None]
        if not alive:
            break
        if time.time() >= end:
            timed_out = True
            break
        if not battle_started:
            try:
                with open(log_a, "r", errors="replace") as f:
                    battle_started = "Initialized battle-" in f.read()
            except OSError:
                pass
        if not battle_started and len(alive) < len(procs):
            timed_out = True
            break
        time.sleep(0.5)
    if timed_out or not ready:
        for p in (pa, pb):
            if p is not None and p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except OSError:
                    pass
                p.wait(timeout=30)
    duration = time.time() - t0
    fa.close()
    fb.close()

    turns_a, winner_a, tag_a = _scan_log(log_a)
    turns_b, winner_b, tag_b = _scan_log(log_b)
    battle_tag = tag_a or tag_b
    winner_user = winner_a or winner_b
    winner = {ua: "p1", ub: "p2"}.get((winner_user or "").lower())

    # teams -> one json per game
    teams, missing = {}, []
    for side, user in (("p1", ua), ("p2", ub)):
        path = None
        if battle_tag:
            cand = os.path.join(dump_dir, fmt, "{}_{}.txt".format(battle_tag, user))
            if os.path.isfile(cand):
                path = cand
        if path is None:
            missing.append(side)
            continue
        with open(path) as f:
            raw = f.read()
        teams[side] = {"user": user, "team": parse_team_export(raw), "export": raw}
        if not keep_sampled:
            # foul-play mirrors every dump into teams/teams/<gen>/sampled/;
            # at farm scale that directory would grow by 2 files per game
            mirror = os.path.join(
                FP_DIR, "teams", "teams", fmt[:4], "sampled",
                "{}_{}".format(battle_tag, user),
            )
            try:
                os.remove(mirror)
            except OSError:
                pass

    ok = (
        pa is not None and pa.returncode == 0 and pb.returncode == 0
        and winner is not None and not missing and not timed_out
    )
    if teams:
        # Two shapes in one file, on purpose:
        #   p1/p2 at top level      -> harvest.py (reveal-head labels)
        #   teams.{p1,p2}.{name,id,team} + meta -> check_replays.py
        # The conformance checker reads the nested shape; without it, it still
        # replays the log but resolves ZERO teams, so exact-damage membership
        # reports 0 events and the game is only half-checked. Verified against
        # a real farm game: with this wrapper the checker asserts damage
        # membership, without it "direct-damage events 0".
        blob = dict(teams)
        blob["teams"] = {
            side: {"name": t["user"], "id": side, "team": t["team"]}
            for side, t in teams.items()
        }
        blob["meta"] = {
            "game_id": game_id,
            "format": fmt,
            "battle_tag": battle_tag,
            "p1_name": ua,
            "p2_name": ub,
        }
        with open(os.path.join(out_dir, "{}.teams.json".format(game_id)), "w") as f:
            json.dump(blob, f)
    _gzip_move(log_a, os.path.join(out_dir, "{}.p1.log.gz".format(game_id)))
    _gzip_move(log_b, os.path.join(out_dir, "{}.p2.log.gz".format(game_id)))
    shutil.rmtree(work, ignore_errors=True)

    # Which checkpoint played which side, per game. RL harvesting keeps rows
    # ONLY from the current policy's sides, so without this the manifest cannot
    # tell on-policy rows from the opponent's and the update trains on both.
    ck_a, ck_b = side_nets()
    # Which .bin played which side, same reason as ckpt_p1/ckpt_p2: a duel's
    # result is only attributable to an arm if the manifest says which arm sat
    # on the winning side. Mirrored pairs swap them, so the game_id alone cannot.
    nn_a, nn_b = side_weights()
    rec = {
        "game_id": game_id,
        "lane": lane,
        "ckpt_p1": os.path.basename(ck_a) if ck_a else None,
        "ckpt_p2": os.path.basename(ck_b) if ck_b else None,
        "nn_p1": os.path.basename(nn_a) if nn_a else None,
        "nn_p2": os.path.basename(nn_b) if nn_b else None,
        "winner": winner,
        "turns": max(turns_a, turns_b),
        "duration_s": round(duration, 2),
        "boot_s": round(boot_s, 2),
        "battle_tag": battle_tag,
        "format": fmt,
        "ok": ok,
    }
    if not ok:
        rec["error"] = (
            "timeout" if timed_out else
            "acceptor_never_ready" if not ready else
            "missing_teams:{}".format(",".join(missing)) if missing else
            "no_winner" if winner is None else
            "exit_a={} exit_b={}".format(
                None if pa is None else pa.returncode, pb.returncode)
        )
    return rec


def main():
    ap = argparse.ArgumentParser(description="play one farm game")
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--game-id", default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--format", default="gen9randombattle")
    ap.add_argument("--emit-rows-dir", default=None,
                    help="passed through to foul-play as " + EMIT_FLAG +
                         " <dir>/<game_id>/<side>; stripped if unsupported")
    # 180, not 900/300: net-only RL games have no search in the loop at all, and
    # farm1's p90 was 45.8 s WITH a 50 ms teacher search. A ceiling far above the
    # real distribution only ever protects zombie lanes -- farm1 spent 62% of ALL
    # lane-time parked on dead partners. Search-heavy duels pass their own value.
    ap.add_argument("--timeout-s", type=int, default=180)
    # DEBUG, not INFO: the conformance checker replays the `|`-prefixed PS
    # protocol frames, which only appear at DEBUG. Run 1 shipped 449,899 games
    # at INFO and none of them can be swept for engine correctness as a result.
    ap.add_argument("--log-level", default="DEBUG")
    ap.add_argument("--keep-sampled", action="store_true")
    a = ap.parse_args()
    gid = a.game_id or "l{}-{}".format(a.lane, int(time.time() * 1000))
    rec = play_game(a.lane, gid, a.out, port=a.port, fmt=a.format,
                    emit_root=a.emit_rows_dir, timeout_s=a.timeout_s,
                    log_level=a.log_level, keep_sampled=a.keep_sampled)
    print(json.dumps(rec))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
