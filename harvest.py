"""harvest.py -- join a farm output dir into training shards.

Walks <farm_dir> for per-game row files, then for each game:
  * fills `win` (0/1) from the manifest's winner,
  * fills `opp_action` from the other side's same-turn row,
  * attaches `reveal_species` (true species of the them_unrevealed slots)
    from teams.json -- LOCAL games only; ladder rows stay censored (null).

Accepted farm layout (discovered, not hard-coded):
  **/ *.rows.jsonl[.gz]        rows; game_id/side read from the rows themselves
  **/ manifest*.jsonl[.gz]     one line per game: {"game_id":..,"winner":"p1"|"p2", ...}
  **/ *teams.json              {game_id: {"p1":[...],"p2":[...]}}  or a single-game
                               {"game_id":..,"p1":[...],"p2":[...]}; team entries may
                               be species strings or dicts with a species/name key.

Output: shard-NNNN.jsonl.gz (<=50k rows each) + a stats JSON line on stdout.
"""

import argparse
import glob
import gzip
import io
import json
import math
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

SHARD_ROWS = 50_000
_RESOLVE_STATS = {"parent": 0, "alias": 0, "raw_fallback": 0}
_GROUP_RE = re.compile(r"^g\d+$")   # server-group dirs: g0..g15
_norm_re = re.compile(r"[^a-z0-9]")


def norm(s) -> str:
    return _norm_re.sub("", str(s).lower()) if s is not None else ""


def _open(path: str):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, encoding="utf-8")


def _iter_jsonl(path: str):
    with _open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[warn] {path}:{ln} bad json, skipped")


def _species_list(team) -> List[str]:
    out = []
    if isinstance(team, dict):
        team = team.get("team") or team.get("pokemon") or list(team.values())
    for m in team or []:
        if isinstance(m, str):
            out.append(m)
        elif isinstance(m, dict):
            out.append(m.get("species") or m.get("name") or "")
    return [s for s in out if s]


def _group_of(path: str, depth: int) -> str:
    """The server-group dir (`g0`..`g15`) `depth` levels above `path`."""
    d = path
    for _ in range(depth):
        d = os.path.dirname(d)
    return os.path.basename(d)


def _qual(group: str, gid: str) -> str:
    """Qualify a game id with its server group.

    Each group on a box runs its OWN run_farm process, numbering lanes from 1
    with the same start timestamp, so `<ts>-l1-000001` occurs in EVERY group
    that started in the same second. Unqualified, those distinct games collide:
    their rows merge into one bucket and all but one inherit the WRONG winner.
    Measured on run 1: box-10 harvested 3,808 games from ~14,000 games' worth
    of rows (177 rows/game against a true ~48), i.e. ~70% of games merged.
    """
    # Only qualify for the real farm layout (farm/g<k>/...). Flat layouts --
    # the selftest's, and any hand-assembled dir -- have no group component,
    # and inventing one there would key rows differently from teams/winners and
    # silently unjoin the whole corpus.
    return "{}/{}".format(group, gid) if _GROUP_RE.match(group or "") else gid


def load_side_info(farm_dir: str):
    """-> (winner_by_game, teams_by_game, battle_tag_aliases, ckpt_by_game_side)"""
    winners: Dict[str, str] = {}
    teams: Dict[str, Dict[str, List[str]]] = {}
    aliases: Dict[str, str] = {}
    ckpts: Dict[str, Dict[str, str]] = {}
    for path in sorted(glob.glob(os.path.join(farm_dir, "**", "manifest*.jsonl*"),
                                 recursive=True)):
        for rec in _iter_jsonl(path):
            gid = rec.get("game_id") or rec.get("id")
            if not gid:
                continue
            gid = _qual(_group_of(path, 1), gid)
            w = rec.get("winner")
            if w:
                winners[gid] = w
            if rec.get("ckpt_p1") or rec.get("ckpt_p2"):
                ckpts[gid] = {s: rec.get("ckpt_" + s) for s in ("p1", "p2")}
            # battle tags are per-server-run and are what the rows carry;
            # keep the alias so load_rows can join them to this stable gid
            tag = rec.get("battle_tag")
            if tag:
                # tags reset per server restart, so qualify these too
                aliases[_qual(_group_of(path, 1), tag)] = gid
            if rec.get("p1") or rec.get("teams"):
                t = rec.get("teams") or rec
                if t.get("p1"):
                    teams[gid] = {s: _species_list(t.get(s)) for s in ("p1", "p2")}
    for path in sorted(glob.glob(os.path.join(farm_dir, "**", "*teams.json"),
                                 recursive=True)):
        with open(path) as f:
            try:
                blob = json.load(f)
            except json.JSONDecodeError:
                print(f"[warn] {path} bad json, skipped")
                continue
        recs = [blob] if "p1" in blob else list(blob.values()) if isinstance(blob, dict) else []
        # the farm writes <game_id>.teams.json holding a bare {"p1":..,"p2":..}
        # with NO game_id inside, so the filename is the only carrier of the id;
        # without this fallback every single-game sidecar was dropped and the
        # reveal head got zero labels (measured: local_games 0 of 20).
        file_gid = os.path.basename(path)
        for suffix in (".teams.json", "_teams.json", ".json"):
            if file_gid.endswith(suffix):
                file_gid = file_gid[: -len(suffix)]
                break
        keys = [blob.get("game_id") or file_gid] if "p1" in blob else \
            (list(blob.keys()) if isinstance(blob, dict) else [])
        for gid, rec in zip(keys, recs):
            if not isinstance(rec, dict):
                continue
            gid = gid or rec.get("game_id")
            if not gid:
                continue
            gid = _qual(_group_of(path, 1), gid)
            teams[gid] = {s: _species_list(rec.get(s)) for s in ("p1", "p2")}
            if rec.get("winner"):
                winners.setdefault(gid, rec["winner"])
            if rec.get("battle_tag"):
                aliases[rec["battle_tag"]] = gid
    return winners, teams, aliases, ckpts


def winners_from_logs(farm_dir: str) -> Dict[str, str]:
    """Recover `winner` for games whose manifest entry was lost.

    A box that is spot-reclaimed and relaunched writes a FRESH manifest.jsonl
    and syncs it to the same S3 key, clobbering the previous incarnation's.
    The per-game row dirs and logs survive (unique names), so the rows are
    intact but their outcome label is gone -- measured on run 1: 476 of 626
    games in one server group, 2,485 of 4,288 on one box, ~58% corpus-wide.
    Those rows would train the policy head fine and the VALUE head not at all,
    which is the one channel we cannot cheaply regenerate.

    The side-1 log carries `Challenging <opponent>` and the final
    `Winner: <username>`, so the outcome resolves without knowing our own
    username: winner == the challenged name means side 2 won.
    """
    out: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(farm_dir, "**", "*.p1.log*"),
                                 recursive=True)):
        base = os.path.basename(path)
        for suf in (".p1.log.gz", ".p1.log"):
            if base.endswith(suf):
                gid = base[: -len(suf)]
                break
        else:
            continue
        opponent = winner = None
        try:
            with _open(path) as f:
                for line in f:
                    if opponent is None and "Challenging " in line:
                        opponent = line.split("Challenging ", 1)[1].strip().rstrip(".")
                    elif "Winner: " in line:
                        winner = line.split("Winner: ", 1)[1].strip()
        except OSError:
            continue
        if winner and opponent:
            out[_qual(_group_of(path, 1), gid)] = \
                "p2" if norm(winner) == norm(opponent) else "p1"
    return out


def load_rows(farm_dir: str,
              known: Optional[Dict[str, str]] = None) -> Dict[str, List[dict]]:
    """Group rows by the game id the MANIFEST uses.

    foul-play stamps each row with the server's battle tag
    (`battle-gen9randombattle-30`), which resets whenever the local server
    restarts, so the farm assigns its own stable id and records the battle tag
    alongside it. Joining on the row's own id silently matched nothing: every
    game harvested with win=null and the value head trained on no labels at
    all (measured: local_games 0 / games_missing_winner 20, value_auc nan).
    Resolution order: the farm's own directory name (rows/<game_id>/<side>/),
    then a battle_tag alias from the manifest, then the raw row id.
    """
    known = known or {}
    games: Dict[str, List[dict]] = defaultdict(list)
    # Resolution provenance. The raw fallback is a battle TAG, and tags reset
    # whenever a local server restarts, so two different games can share one --
    # merging them under a single id and giving half the rows the wrong winner.
    # A non-zero `rows_unresolved` means exactly that is happening; it is the
    # signal that `known` is missing ids (partial sync, or teams/logs absent).
    global _RESOLVE_STATS
    _RESOLVE_STATS = {"parent": 0, "alias": 0, "raw_fallback": 0}
    files = sorted(glob.glob(os.path.join(farm_dir, "**", "*.rows.jsonl*"), recursive=True))
    for path in files:
        # .../rows/<farm_game_id>/<side>/<battle_tag>_<side>.rows.jsonl
        # .../g<k>/rows/<gid>/<side>/file.rows.jsonl -> g<k> is FOUR dirnames
        # up (side, gid, rows, g<k>), not three ("rows" is its own level)
        group = _group_of(path, 4)
        parent = _qual(group, os.path.basename(
            os.path.dirname(os.path.dirname(path))))
        for row in _iter_jsonl(path):
            raw = row.get("game_id")
            raw = _qual(group, raw) if raw else raw
            if parent in known:
                _RESOLVE_STATS["parent"] += 1
            elif raw in known:
                _RESOLVE_STATS["alias"] += 1
            else:
                _RESOLVE_STATS["raw_fallback"] += 1
            gid = parent if parent in known else known.get(raw, raw)
            if not gid:
                continue
            # the row keeps its own id for provenance; the shard carries the
            # joined id so downstream splits group by real game
            if gid != raw:
                row["battle_tag"] = raw
                row["game_id"] = gid
            games[gid].append(row)
    return games


def fill_game(rows: List[dict], winner: Optional[str],
              team: Optional[Dict[str, List[str]]]) -> List[dict]:
    """Fill win / opp_action / reveal_species in place; returns rows in order."""
    by_side: Dict[str, List[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (int(r.get("turn", 0)),
                                         str(r.get("side")))):
        by_side[r["side"]].append(r)
    # index within (side, turn) so multi-decision turns pair positionally
    pos: Dict[tuple, List[dict]] = defaultdict(list)
    for side, rs in by_side.items():
        for r in rs:
            pos[(side, int(r.get("turn", 0)))].append(r)

    out = []
    for side, rs in by_side.items():
        other = "p2" if side == "p1" else "p1"
        for r in rs:
            turn = int(r.get("turn", 0))
            i = pos[(side, turn)].index(r)
            peers = pos[(other, turn)]
            if i < len(peers):
                a = peers[i].get("action") or {}
                r["opp_action"] = {"slot": a.get("slot"), "name": a.get("name")}
            else:
                r["opp_action"] = None
            r["win"] = None if winner is None else int(winner == side)
            r["reveal_species"] = None
            if team and team.get(other):
                seen = {norm(m.get("species")) for m in (r.get("them") or []) if m}
                hidden = sorted(s for s in team[other] if norm(s) not in seen)
                n = int(r.get("them_unrevealed_count") or len(hidden))
                r["reveal_species"] = hidden[:n] if hidden else []
            out.append(r)
    out.sort(key=lambda r: (int(r.get("turn", 0)), str(r.get("side"))))
    return out


class ShardWriter:
    def __init__(self, outdir: str, rows_per_shard: int = SHARD_ROWS):
        os.makedirs(outdir, exist_ok=True)
        self.outdir, self.cap = outdir, rows_per_shard
        self.n = self.idx = 0
        self.f = None

    def write(self, row: dict) -> None:
        if self.f is None or self.n >= self.cap:
            self._roll()
        self.f.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.n += 1

    def _roll(self) -> None:
        if self.f:
            self.f.close()
            self.idx += 1
        path = os.path.join(self.outdir, f"shard-{self.idx:04d}.jsonl.gz")
        self.f = io.TextIOWrapper(gzip.open(path, "wb", compresslevel=6), encoding="utf-8")
        self.n = 0

    def close(self) -> int:
        if self.f:
            self.f.close()
        return self.idx + 1 if self.f else 0


def team_pair_audit(teams: Dict[str, Dict[str, List[str]]],
                    hashes_out: Optional[str] = None) -> Dict[str, int]:
    """No-reused-team-pairs guarantee (Sally 2026-08-09): hash each game's
    (p1 team, p2 team) pair — species+moves-level, order-independent within a
    side — and count exact collisions across the corpus. The server generates
    teams fresh per battle from OS-entropy-seeded PRNGs, so any collision at
    1M scale points at a seeding defect and must be surfaced, not assumed away.
    """
    import hashlib
    seen: Dict[str, str] = {}
    dups = 0
    order: List[tuple] = []
    for gid, t in teams.items():
        key = hashlib.sha1(json.dumps(
            [sorted(t.get("p1") or []), sorted(t.get("p2") or [])],
            sort_keys=True).encode()).hexdigest()
        order.append((key, gid))
        if key in seen:
            dups += 1
            print(f"[warn] duplicate team pair: {gid} == {seen[key]}")
        else:
            seen[key] = gid
    # The hashes themselves are the artifact the RUN-WIDE gate needs: a per-box
    # audit cannot see a pair repeated across boxes or across iterations, and
    # servers reseed hundreds of times over a night. 160k hashes is ~7 MB.
    if hashes_out:
        with open(hashes_out, "w") as f:
            for key, gid in order:
                f.write(f"{key}\t{gid}\n")
    return {"team_pairs": len(seen), "duplicate_pairs": dups}


def vs_anchor_stats(winners: Dict[str, str], ckpts: Dict[str, Dict[str, str]],
                    cur: str, anchor: str) -> Dict[str, Any]:
    """Win rate of `cur` against `anchor` over the generated games.

    This is the STOCHASTIC head-to-head (generation runs at tau=1.0), which the
    argmax anchor duel cannot see. It is free -- the games were played anyway --
    and at ~1,000 anchor games per iteration it resolves ~+-11 Elo, far tighter
    than a 300-game duel, so it is the early-warning channel for a policy that
    is drifting between duels.
    """
    n = w = 0
    for gid, side_ck in ckpts.items():
        c1, c2 = side_ck.get("p1"), side_ck.get("p2")
        win = winners.get(gid)
        if not win or not c1 or not c2:
            continue
        if c1 == cur and c2 == anchor:
            me = "p1"
        elif c2 == cur and c1 == anchor:
            me = "p2"
        else:
            continue
        n += 1
        w += int(win == me)
    out = {"vs_anchor_games": n, "vs_anchor_wins": w,
           "vs_anchor_winrate": round(w / n, 4) if n else None}
    if n:
        s = min(max(w / n, 1e-9), 1 - 1e-9)
        out["vs_anchor_elo"] = round(-400.0 * math.log10(1.0 / s - 1.0), 1)
    return out


def harvest(farm_dir: str, outdir: str, rows_per_shard: int = SHARD_ROWS,
            only_ckpt: Optional[str] = None,
            pair_hashes: Optional[str] = None,
            anchor_ckpt: Optional[str] = None) -> Dict[str, Any]:
    """`only_ckpt` (a checkpoint BASENAME) keeps rows only from the sides that
    checkpoint played -- the on-policy filter the policy gradient requires.
    An RL iteration generates against a pool of older opponents, and those
    opponents' rows are off-policy: training on them is a policy gradient with
    the wrong behaviour distribution, which is not a small bias but a different
    algorithm. Sides are read per game from the manifest's ckpt_p1/ckpt_p2.
    """
    winners, teams, aliases, ckpts = load_side_info(farm_dir)
    # manifest wins where present; logs fill the gap left by clobbered manifests
    recovered = winners_from_logs(farm_dir)
    n_recovered = 0
    for gid, w in recovered.items():
        if gid not in winners:
            winners[gid] = w
            n_recovered += 1
    pair_audit = team_pair_audit(teams, hashes_out=pair_hashes)
    known = dict(aliases)
    known.update({g: g for g in set(winners) | set(teams)})
    games = load_rows(farm_dir, known)
    w = ShardWriter(outdir, rows_per_shard)
    n_rows = n_games = n_local = n_nowin = n_off = 0
    turns = 0
    for gid in sorted(games):
        # fill_game FIRST, then filter: opp_action is joined from the other
        # side's same-turn row, so dropping the opponent's rows before the join
        # would blank the aux head's labels on exactly the rows we keep.
        rows = fill_game(games[gid], winners.get(gid), teams.get(gid))
        if only_ckpt:
            keep = {s for s, c in (ckpts.get(gid) or {}).items() if c == only_ckpt}
            before = len(rows)
            rows = [r for r in rows if r.get("side") in keep]
            n_off += before - len(rows)
        if not rows:
            continue
        n_games += 1
        if winners.get(gid) is None:
            n_nowin += 1
        if teams.get(gid):
            n_local += 1
        turns += max(int(r.get("turn", 0)) for r in rows)
        for r in rows:
            w.write(r)
            n_rows += 1
    stats = {
        **pair_audit, "winners_recovered_from_logs": n_recovered,
             "rows_unresolved": _RESOLVE_STATS["raw_fallback"],
             "rows_by_parent": _RESOLVE_STATS["parent"],
             "games": n_games, "rows": n_rows,
             "mean_turns": round(turns / n_games, 2) if n_games else 0.0,
             "rows_per_game": round(n_rows / n_games, 2) if n_games else 0.0,
             "local_games": n_local, "games_missing_winner": n_nowin,
             "only_ckpt": only_ckpt, "rows_discarded_offpolicy": n_off,
             "shards": w.close(), "outdir": os.path.abspath(outdir)}
    if only_ckpt and anchor_ckpt:
        stats.update(vs_anchor_stats(winners, ckpts, only_ckpt, anchor_ckpt))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("farm_dir")
    ap.add_argument("outdir")
    ap.add_argument("--rows-per-shard", type=int, default=SHARD_ROWS)
    ap.add_argument("--only-ckpt", default=None,
                    help="checkpoint basename; keep only rows from the sides "
                         "that checkpoint played (on-policy RL filter)")
    ap.add_argument("--pair-hashes", default=None,
                    help="write '<sha1>\\t<game_id>' per game for the run-wide "
                         "no-repeated-team-pairs gate")
    ap.add_argument("--anchor-ckpt", default=None,
                    help="anchor basename; adds the stochastic head-to-head "
                         "win rate of --only-ckpt vs this anchor")
    a = ap.parse_args()
    print(json.dumps(harvest(a.farm_dir, a.outdir, a.rows_per_shard, a.only_ckpt,
                             a.pair_hashes, a.anchor_ckpt)))
