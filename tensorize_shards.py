#!/usr/bin/env python3
"""Pre-encode harvested jsonl shards into stacked TENSOR shards.

    python tensorize_shards.py <shards_dir> <tshards_dir> [--jobs N]

`encode_row` is pure Python and runs once per row, so on the BC runs it cost
more wall-clock than the 3.4M-param model's matmuls. In the RL loop that cost
sits on the single trainer's critical path every iteration, while the gen fleet
(6 boxes, 384 vCPU) sits idle waiting for the next GO. Encoding on the box that
generated the rows moves it off the critical path entirely, and a trainer that
reads ready tensors is also the prerequisite for a GPU trainer later.

The jsonl shards stay the ARCHIVAL SOURCE OF TRUTH: tensors are derived, are
regenerable from jsonl at any time, and are tied to the current vocab.json +
tensorize.py. If either changes, delete the tensor shards and re-run; never
"fix" a tensor shard in place.

Output: one `shard-NNNN.pt` per input `shard-NNNN.jsonl.gz`, each a dict of
stacked tensors exactly as RowDataset holds them.
"""

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import _encode_file  # noqa: E402


def _convert(job):
    path, outdir = job
    enc = _encode_file(path)
    if enc is None:
        return None, 0
    base = os.path.basename(path)
    for suf in (".jsonl.gz", ".jsonl"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    out = os.path.join(outdir, base + ".pt")
    torch.save(enc, out)
    return out, int(enc["action"].size(0))


def convert(shards_dir, outdir, jobs=4):
    paths = sorted(glob.glob(os.path.join(shards_dir, "*.jsonl.gz"))) \
        if os.path.isdir(shards_dir) else sorted(glob.glob(shards_dir))
    if not paths:
        raise SystemExit("no jsonl shards matched %s" % shards_dir)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    n = 0
    made = []
    # spawn, not fork: torch's thread pools and mutexes are already live by the
    # time this runs, and fork copies them mid-state (see train.py from_shards).
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, jobs), mp_context=ctx) as ex:
        for out, k in ex.map(_convert, [(p, outdir) for p in paths]):
            if out:
                made.append(out)
                n += k
    dt = time.time() - t0
    return {"jsonl_shards": len(paths), "tensor_shards": len(made), "rows": n,
            "wall_s": round(dt, 2), "rows_per_s": round(n / max(dt, 1e-9), 1),
            "bytes": sum(os.path.getsize(p) for p in made),
            "outdir": os.path.abspath(outdir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shards_dir")
    ap.add_argument("outdir")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    print(json.dumps(convert(a.shards_dir, a.outdir, a.jobs)))
