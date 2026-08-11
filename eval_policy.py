"""eval_policy.py -- score a checkpoint on held-out rows.

  python eval_policy.py --ckpt runs/a/ckpt.pt --shards data/shards --held-out-only

Reports policy top-1/top-3, value AUC + ECE + Brier, opponent-action top-1 and
reveal top-1.  (The SPRT play-harness is a later phase; this is offline only.)
"""

import argparse
import json

import torch
from torch.utils.data import DataLoader

from model import TrueStateNet
from train import RowDataset, evaluate, is_val, read_shards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shards", required=True, help="dir of shard-*.jsonl.gz (or a glob)")
    ap.add_argument("--held-out-only", action="store_true",
                    help="keep only rows the checkpoint's val split held out")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = TrueStateNet(blob.get("vocab_sizes"))
    net.load_state_dict(blob["model"])
    net.eval()

    rows = read_shards(a.shards)
    if a.held_out_only:
        pct = int(blob.get("args", {}).get("val_pct", 5))
        rows = [r for r in rows if is_val(r.get("game_id", ""), pct)]
    if not rows:
        raise SystemExit("no rows to evaluate")

    dl = DataLoader(RowDataset(rows), batch_size=a.batch_size)
    w = {"policy": 1.0, "value": 1.0, "opp": 0.0, "reveal": 0.0}
    m = evaluate(net, dl, w)

    # extras evaluate() does not cover: policy top-3 and value Brier
    top3 = n = 0
    brier = 0.0
    nv = 0
    with torch.no_grad():
        for b in dl:
            out = net(b["ids"], b["num"], b["ttype"], b["active_us"], b["legal"])
            k = min(3, out["policy"].size(-1))
            sel = b["action"] >= 0
            hits = out["policy"].topk(k, dim=-1).indices == b["action"].unsqueeze(-1)
            top3 += int(hits[sel].any(-1).sum())
            n += int(sel.sum())
            sv = b["win"] >= 0
            p = torch.sigmoid(out["value"])[sv]
            brier += float(((p - b["win"][sv]) ** 2).sum())
            nv += int(sv.sum())
    m["policy_top3"] = top3 / max(n, 1)
    m["value_brier"] = brier / max(nv, 1)
    m["ckpt"] = a.ckpt
    m["epoch"] = blob.get("epoch")
    m["n_eval_rows"] = len(rows)
    m["n_games"] = len({r.get("game_id") for r in rows})

    if a.json:
        print(json.dumps(m))
    else:
        for k2 in ["ckpt", "epoch", "n_eval_rows", "n_games", "policy_top1", "policy_top3",
                   "value_auc", "value_ece", "value_brier", "opp_top1", "reveal_top1",
                   "loss_policy", "loss_value"]:
            v = m.get(k2)
            print(f"{k2:15s} {v:.4f}" if isinstance(v, float) else f"{k2:15s} {v}")


if __name__ == "__main__":
    main()
