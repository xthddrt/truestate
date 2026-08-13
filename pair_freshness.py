#!/usr/bin/env python3
"""Are these duel games' team pairs FRESH -- unseen by training, unrepeated?

A promotion duel is only out-of-sample if the team pairs it played were not in
the corpus the candidate trained on. The v7 corpus burned 1,055,145 pairs and
published their hashes, so "out-of-sample" is checkable rather than assumed:

    aws s3 cp s3://pokebot-valuenet-389825051723/v7/corpus_1m/pair_hashes_corpus.txt.gz .
    python truestate/pair_freshness.py --corpus pair_hashes_corpus.txt.gz \\
        --games arm_a_dir arm_b_dir arm_c_dir

Two distinct guarantees, both required and neither implying the other:

  BURNED   a duel pair that also appears in the training corpus -- the duel is
           partly measuring memorization on that game.
  REPEATED a duel pair used twice, within one arm or ACROSS arms. Arms are meant
           to be independent samples; a shared pair correlates their errors, so
           pooling their Elo understates the width of the interval.

The hash is computed by harvest.team_pair_audit -- IMPORTED, not reimplemented,
because a hash that drifts from the corpus's own hash silently reports zero
collisions forever, which is indistinguishable from success.

Exits non-zero if anything is burned or repeated, naming the games, so a duel
runner can gate on it. Teams come from the PS server's own per-battle PRNG and
cannot be chosen in advance, so this is necessarily a POST-HOC audit: the
remedy for a hit is to drop those games and play replacements, not to reroll.
"""

import argparse
import glob
import gzip
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from harvest import _species_list, team_pair_audit  # noqa: E402


def load_games(dirs):
    """-> {game_id: {"p1": [species], "p2": [species]}} over every teams.json."""
    teams = {}
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "**", "*.teams.json"),
                                     recursive=True)):
            with open(path) as f:
                try:
                    blob = json.load(f)
                except json.JSONDecodeError:
                    print("[warn] %s bad json, skipped" % path)
                    continue
            if "p1" not in blob:
                continue
            # qualify by directory so the same game_id in two arms cannot
            # collide in this dict and hide a genuine cross-arm repeat
            gid = "%s/%s" % (os.path.basename(os.path.abspath(d)),
                             os.path.basename(path)[: -len(".teams.json")])
            teams[gid] = {s: _species_list(blob.get(s)) for s in ("p1", "p2")}
    return teams


def corpus_hashes(path):
    op = gzip.open if path.endswith(".gz") else open
    out = set()
    with op(path, "rt") as f:
        for line in f:
            h = line.split("\t", 1)[0].strip()
            if h:
                out.add(h)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", required=True,
                    help="duel output dirs holding <game_id>.teams.json")
    ap.add_argument("--corpus", default=None,
                    help="pair_hashes_corpus.txt.gz (burned training pairs). "
                         "Omit to check only for REPEATS across --games.")
    a = ap.parse_args()

    teams = load_games(a.games)
    if not teams:
        raise SystemExit("no *.teams.json found under: %s" % " ".join(a.games))

    # hashes via the canonical implementation; it also prints in-sample dups
    with tempfile.NamedTemporaryFile("r+", suffix=".txt") as tf:
        audit = team_pair_audit(teams, hashes_out=tf.name)
        tf.seek(0)
        rows = [ln.rstrip("\n").split("\t") for ln in tf if ln.strip()]

    burned = []
    if a.corpus:
        seen = corpus_hashes(a.corpus)
        print("corpus         : %d burned pairs from %s"
              % (len(seen), os.path.basename(a.corpus)))
        burned = [(h, g) for h, g in rows if h in seen]

    print("duel games     : %d" % len(teams))
    print("distinct pairs : %d" % audit["team_pairs"])
    print("repeated pairs : %d" % audit["duplicate_pairs"])
    print("burned pairs   : %s"
          % (len(burned) if a.corpus else "not checked (no --corpus)"))
    for h, g in burned[:20]:
        print("  BURNED %s %s" % (h[:12], g))

    bad = audit["duplicate_pairs"] + len(burned)
    print("verdict        : %s" % ("FRESH" if bad == 0 else "CONTAMINATED"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
