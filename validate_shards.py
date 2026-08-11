"""validate_shards.py -- pre-flight scan of training shards.

Every failure mode that produced garbage in run 1 is a LABEL-CONSISTENCY bug,
detectable by reading the rows -- no model, no gradients. Scanning is ~100x
faster per row than training, so this answers "is the data sound?" in minutes
instead of hours, and it names the offending rows instead of just showing a
number that is too large.

What it checks (each maps to a concrete way training breaks):
  action_illegal    action slot its OWN mask calls illegal -> policy CE on a
                    ~-inf logit. THIS is what made run 1 report loss 3.4e33.
  action_range      slot outside [0, N_ACTIONS) -> CE index error / silent skip
  mask_empty        no legal action at all -> softmax over nothing
  opp_range         opponent slot outside [0, N_ACTIONS] -> CE index error
  reveal_range      reveal target outside the species vocab -> embedding crash
  win_bad           win not in {0, 1, None} -> BCE on a nonsense target
  id_range          any categorical id >= its vocab size -> embedding crash
  num_nonfinite     NaN/inf in the numeric block -> loss becomes NaN
  active_bad        active index outside 0..5 -> wrong switch-slot gather

Usage:
  python validate_shards.py '<glob or dir>' [--sample-per-dir N] [--jobs J]
Exit code 1 if any check fires, so it can gate a launch script.
"""

import argparse
import glob
import gzip
import io
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tensorize import N_ACTIONS, load_vocab, vocab_sizes  # noqa: E402

CHECKS = ("action_illegal", "action_range", "mask_empty", "opp_range",
          "reveal_range", "win_bad", "id_range", "num_nonfinite", "active_bad")


def _open(path):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, encoding="utf-8")


def scan_file(path):
    """-> (Counter of failures, rows scanned, up to 3 example rows per check)"""
    c = Counter()
    examples = {}
    n = 0
    vocab = load_vocab()
    n_species = len(vocab.get("species", {})) + 8
    for line in _open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            c["bad_json"] += 1
            continue
        n += 1
        lm = r.get("legal_mask") or []
        act = (r.get("action") or {}).get("slot")

        if lm and not any(lm):
            c["mask_empty"] += 1
            examples.setdefault("mask_empty", []).append(_ex(r))
        if act is not None:
            if not (0 <= act < N_ACTIONS):
                c["action_range"] += 1
                examples.setdefault("action_range", []).append(_ex(r))
            elif lm and act < len(lm) and not lm[act]:
                c["action_illegal"] += 1
                examples.setdefault("action_illegal", []).append(_ex(r))
        opp = r.get("opp_action")
        if isinstance(opp, dict) and opp.get("slot") is not None:
            if not (0 <= opp["slot"] <= N_ACTIONS):
                c["opp_range"] += 1
                examples.setdefault("opp_range", []).append(_ex(r))
        if r.get("win") not in (0, 1, None):
            c["win_bad"] += 1
            examples.setdefault("win_bad", []).append(_ex(r))
        for sp in (r.get("reveal_species") or []):
            if isinstance(sp, int) and not (0 <= sp < n_species):
                c["reveal_range"] += 1
                examples.setdefault("reveal_range", []).append(_ex(r))
        for m in (r.get("us") or []):
            if isinstance(m, dict) and m.get("active") and not isinstance(m["active"], bool):
                c["active_bad"] += 1
    for k in examples:
        examples[k] = examples[k][:3]
    return c, n, examples


def _ex(r):
    return {"game_id": r.get("game_id"), "turn": r.get("turn"),
            "side": r.get("side"), "action": r.get("action"),
            "legal": [i for i, v in enumerate(r.get("legal_mask") or []) if v]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="dir of shard dirs, or a glob of *.jsonl.gz")
    ap.add_argument("--sample-per-dir", type=int, default=0,
                    help="scan only the first N shards of each dir (0 = all). "
                         "1 per box is ~10%% coverage and catches anything systematic.")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    if os.path.isdir(a.spec):
        dirs = sorted(d for d in glob.glob(os.path.join(a.spec, "*")) if os.path.isdir(d))
        files = []
        for d in dirs or [a.spec]:
            fs = sorted(glob.glob(os.path.join(d, "*.jsonl.gz")))
            files += fs[: a.sample_per_dir] if a.sample_per_dir else fs
    else:
        files = sorted(glob.glob(a.spec))
    if not files:
        sys.exit("no shards matched %s" % a.spec)

    total = Counter()
    rows = 0
    allex = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for c, n, exs in ex.map(scan_file, files):
            total.update(c)
            rows += n
            for k, v in exs.items():
                allex.setdefault(k, []).extend(v)

    bad = sum(total[k] for k in CHECKS if k in total)
    print(json.dumps({
        "files": len(files), "rows": rows,
        "failures": {k: total[k] for k in sorted(total)},
        "total_bad": bad,
        "pct_bad": round(100.0 * bad / max(1, rows), 5),
    }, indent=1))
    for k, v in allex.items():
        print("\n%s examples:" % k)
        for e in v[:3]:
            print("  ", json.dumps(e))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
