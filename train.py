"""train.py -- CPU training loop for the true-state net.

  python train.py --shards <dir> --epochs 10 --out runs/a
  python train.py --selftest            # 200 synthetic rows through the whole pipeline

Game-level train/val split (md5 of game_id), losses = policy CE (illegal
actions masked) + value BCE + opponent-action CE + reveal CE (local rows
only), cosine LR, checkpoint + val metrics per epoch.
"""

import argparse
import contextlib
import glob
import gzip
import hashlib
import io
import json
import math
import os
import random
import shutil
import tempfile
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import TrueStateNet, param_count
from tensorize import N_ACTIONS, encode_row, load_vocab, vocab_sizes

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ data ---
def read_shards(spec: str) -> List[dict]:
    paths = sorted(glob.glob(os.path.join(spec, "*.jsonl.gz"))) if os.path.isdir(spec) \
        else sorted(glob.glob(spec))
    rows = []
    for p in paths:
        with io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def is_val(game_id: str, val_pct: int) -> bool:
    h = hashlib.md5(str(game_id).encode()).hexdigest()
    return int(h[:8], 16) % 100 < val_pct


class RowDataset(Dataset):
    """Rows encoded ONCE into stacked tensors, then the dicts are dropped.

    Holding parsed rows as Python dicts costs ~14 GB per million rows: the
    9M-row pool needed ~126 GB and OOM-killed a 96 GB box with an empty log,
    and the 22M-row pool sat at 301 GB still loading. The same rows as fixed
    tensors are ~2.8x smaller (measured: 4.98 GB vs ~14 GB per million rows),
    and because `encode_row` is pure Python running per sample, encoding once
    here also removes it from EVERY epoch instead of paying it 6 times in
    DataLoader workers.

    Prefer `from_shards`, which never holds the whole corpus as dicts at all.
    """

    def __init__(self, rows: List[dict], jobs: int = 0):
        vocab = load_vocab()
        if jobs and len(rows) > 50_000:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing as mp
            chunk = max(1, len(rows) // (jobs * 4))
            with ProcessPoolExecutor(max_workers=jobs,
                                     mp_context=mp.get_context("spawn")) as ex:
                samples = list(ex.map(_encode_chunk,
                                      [rows[i:i + chunk]
                                       for i in range(0, len(rows), chunk)]))
            samples = [s for part in samples for s in part]
        else:
            samples = [encode_row(r, vocab) for r in rows]
        rows.clear()                      # free the dicts before stacking
        self.data = {k: torch.stack([s[k] for s in samples])
                     for k in samples[0]}
        samples.clear()

    def __len__(self):
        return len(self.data["action"])

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.data.items()}


    @classmethod
    def from_shards(cls, spec: str, jobs: int = 4):
        """Encode shard-by-shard so peak memory is one shard, not the corpus.

        Reading everything first and encoding after would peak at
        dicts + tensors together: for the 33M-row pool that is ~460 GB + ~165 GB,
        which does not fit the box that is supposed to hold the 165 GB result.
        """
        # PRE-ENCODED tensor shards (tensorize_shards.py) win outright when
        # they exist: the gen fleet already paid the pure-Python encode, so the
        # trainer just loads stacked tensors. jsonl stays the archival source.
        tpaths = sorted(glob.glob(os.path.join(spec, "*.pt"))) \
            if os.path.isdir(spec) else []
        if tpaths:
            parts = [torch.load(p, map_location="cpu", weights_only=True)
                     for p in tpaths]
            obj = cls.__new__(cls)
            obj.data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            n = obj.data["action"].size(0)
            print(f"  loaded {n} pre-encoded rows from {len(tpaths)} tensor shards",
                  flush=True)
            return obj

        paths = sorted(glob.glob(os.path.join(spec, "*.jsonl.gz"))) \
            if os.path.isdir(spec) else sorted(glob.glob(spec))
        if not paths:
            raise SystemExit("no shards matched %s" % spec)
        vocab = load_vocab()
        parts, n = [], 0
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        # SPAWN, not fork. torch has already created its own thread pools and
        # internal mutexes by this point; fork() copies those locks in whatever
        # state they were in, and the pool then deadlocks on shutdown -- the
        # parent parks in futex_do_wait forever with its workers orphaned and
        # the box at 0% CPU, which is exactly how three runs hung silently
        # after reporting a successful encode. spawn starts clean interpreters.
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max(1, jobs), mp_context=ctx) as ex:
            for enc in ex.map(_encode_file, paths):
                if enc is None:
                    continue
                parts.append(enc)
                n += enc["action"].size(0)
                del enc
        obj = cls.__new__(cls)
        obj.data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        parts.clear()
        print(f"  encoded {n} rows from {len(paths)} shards", flush=True)
        print("  concatenating shard tensors...", flush=True)
        return obj


def _encode_file(path: str):
    """Encode one shard and return STACKED tensors, not per-row dicts.

    torch shares a worker's returned tensors through file descriptors
    (torch/multiprocessing/reductions.py `reduce_storage` -> `DupFd`), so a
    list of per-row samples costs ~7 FDs PER ROW: a 50k-row shard asked for
    ~350,000 descriptors and the run died instantly with
    `OSError: [Errno 24] Too many open files`. Stacking here makes it 7 FDs
    per shard regardless of shard size.
    """
    vocab = load_vocab()
    op = (lambda p: io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8")) \
        if path.endswith(".gz") else (lambda p: open(p, encoding="utf-8"))
    out = []
    with op(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(encode_row(json.loads(line), vocab))
    if not out:
        return None
    return {k: torch.stack([s[k] for s in out]) for k in out[0]}


def _encode_chunk(rows: List[dict]):
    vocab = load_vocab()
    return [encode_row(r, vocab) for r in rows]


# ----------------------------------------------------------------- loss ----
def compute_losses(out, batch, w) -> Dict[str, torch.Tensor]:
    L = {}
    L["policy"] = F.cross_entropy(out["policy"], batch["action"], ignore_index=-100)
    win = batch["win"]
    m = win >= 0
    L["value"] = F.binary_cross_entropy_with_logits(out["value"][m], win[m]) \
        if m.any() else torch.zeros((), dtype=out["value"].dtype)
    L["opp"] = F.cross_entropy(out["opp"], batch["opp"], ignore_index=-100)
    rev, tgt = out["reveal"], batch["reveal"]
    L["reveal"] = F.cross_entropy(rev.reshape(-1, rev.size(-1)), tgt.reshape(-1),
                                  ignore_index=-100) if (tgt >= 0).any() \
        else torch.zeros((), dtype=rev.dtype)
    L["total"] = sum(w[k] * v for k, v in L.items() if k in w)
    return L


# -------------------------------------------------------------- metrics ---
def auc(scores: List[float], labels: List[float]) -> float:
    pairs = sorted(zip(scores, labels))
    npos = sum(labels)
    nneg = len(labels) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    rank, i = {}, 0
    ranks = [0.0] * len(pairs)
    while i < len(pairs):                       # average ranks over ties
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    s = sum(r for r, (_, y) in zip(ranks, pairs) if y > 0.5)
    return (s - npos * (npos + 1) / 2) / (npos * nneg)


def ece(probs: List[float], labels: List[float], bins: int = 10) -> float:
    if not probs:
        return float("nan")
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (p > lo or b == 0) and p <= hi]
        if not idx:
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(labels[i] for i in idx) / len(idx)
        tot += len(idx) / len(probs) * abs(conf - acc)
    return tot


@torch.no_grad()
def evaluate(net, loader, w) -> Dict[str, float]:
    net.eval()
    pc = pn = oc = on_ = rc = rn = 0
    vp: List[float] = []
    vy: List[float] = []
    losses = {k: 0.0 for k in ("policy", "value", "opp", "reveal", "total")}
    nb = 0
    for b in loader:
        dev = next(net.parameters()).device
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        out = net(b["ids"], b["num"], b["ttype"], b["active_us"], b["legal"])
        L = compute_losses(out, b, w)
        for k in losses:
            losses[k] += float(L[k])
        nb += 1
        m = b["action"] >= 0
        pc += int((out["policy"].argmax(-1)[m] == b["action"][m]).sum())
        pn += int(m.sum())
        m = b["opp"] >= 0
        oc += int((out["opp"].argmax(-1)[m] == b["opp"][m]).sum())
        on_ += int(m.sum())
        m = b["reveal"] >= 0
        rc += int((out["reveal"].argmax(-1)[m] == b["reveal"][m]).sum())
        rn += int(m.sum())
        m = b["win"] >= 0
        vp += torch.sigmoid(out["value"][m]).tolist()
        vy += b["win"][m].tolist()
    net.train()
    r = {f"loss_{k}": v / max(nb, 1) for k, v in losses.items()}
    r.update({"policy_top1": pc / max(pn, 1), "opp_top1": oc / max(on_, 1),
              "reveal_top1": rc / max(rn, 1) if rn else float("nan"),
              "value_auc": auc(vp, vy), "value_ece": ece(vp, vy), "n_rows": pn})
    return r


# ---------------------------------------------------------------- train ----
def train(args) -> Dict[str, float]:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.val_dir:
        # ablation path: no game-level filtering needed, so stream both pools
        jobs = max(1, args.num_workers or 4)
        ds_tr_pre = RowDataset.from_shards(args.shards, jobs=jobs)
        ds_va_pre = RowDataset.from_shards(args.val_dir, jobs=jobs)
        return _train_encoded(args, ds_tr_pre, ds_va_pre)

    rows = read_shards(args.shards)
    if args.val_dir:
        # data-scaling ablations: every run scores against the SAME fixed val
        # pool (games disjoint from all train pools), so curves are comparable.
        # The hash split would give each run a different 5% of its own pool.
        tr = rows
        va = read_shards(args.val_dir)
    else:
        tr = [r for r in rows if not is_val(r.get("game_id", ""), args.val_pct)]
        va = [r for r in rows if is_val(r.get("game_id", ""), args.val_pct)]
    print(f"rows={len(rows)} train={len(tr)} val={len(va)} "
          f"games={len({r.get('game_id') for r in rows})}")
    if not tr:
        raise SystemExit("no training rows")

    # encode_row is pure Python and runs per sample, so at 8-30M rows the main
    # process spends more wall-clock encoding than the 3.4M-param model spends
    # on matmuls -- torch threads cannot help with that half. Workers move the
    # encode off the training process; persistent_workers keeps them alive
    # across epochs (respawning 32 workers 6 times costs minutes).
    # Encoding is done once, up front, in parallel. After that a batch is a
    # tensor slice, so DataLoader workers would only add IPC overhead -- keep
    # num_workers for the encode fan-out, not for the loader.
    jobs = max(1, args.num_workers or 1)
    ds_tr = RowDataset(tr, jobs=jobs)
    ds_va = RowDataset(va, jobs=jobs) if va else ds_tr
    return _train_encoded(args, ds_tr, ds_va)


def _train_encoded(args, ds_tr, ds_va) -> Dict[str, float]:
    """Everything from encoded datasets onward, shared by both entry paths."""
    # CPU training of the full corpus is 6-24 h (measured 381 rows/s on 4
    # threads, ~2.3k on 48); the model is 3.4M params over 13 tokens, which a
    # single GPU chews through, so `--device auto` is the difference between an
    # overnight run and a coffee break. Everything else is device-agnostic.
    device = resolve_device(args.device)
    print(f"device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
          + (" bf16" if args.bf16 else ""), flush=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    print(f"encoded: train={len(ds_tr)} val={len(ds_va)} samples", flush=True)
    pin = (device.type == "cuda")
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                       drop_last=False, num_workers=0, pin_memory=pin)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, num_workers=0,
                       pin_memory=pin)

    net = TrueStateNet().to(device)
    print(f"params={param_count(net):,}")
    w = {"policy": args.w_policy, "value": args.w_value,
         "opp": args.w_opp, "reveal": args.w_reveal}
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = max(1, args.epochs * math.ceil(len(ds_tr) / args.batch_size))
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    last = {}
    for ep in range(1, args.epochs + 1):
        t0, tot, nb = time.time(), 0.0, 0
        nb_total = len(dl_tr)
        for bi, b in enumerate(dl_tr):
            # Heartbeat. Four training runs died silently -- bad labels, fd
            # exhaustion, a fork deadlock -- and every one looked identical from
            # outside: a live process, no output, no way to tell "slow" from
            # "hung" without an ssh session. A periodic line in the log makes a
            # stall self-evident and lets the watchdog read progress from S3.
            if bi % 200 == 0:
                el = max(1e-9, time.time() - t0)
                seen = (bi + 1) * args.batch_size
                eta = (nb_total - bi - 1) * el / max(1, bi + 1) / 60
                print(f"  ep{ep} batch {bi}/{nb_total} "
                      f"{seen/el:,.0f} rows/s eta {eta:.0f}m", flush=True)
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with autocast_ctx(device, args.bf16):
                out = net(b["ids"], b["num"], b["ttype"], b["active_us"], b["legal"])
                # logits back to fp32 before the losses: bf16 matmuls are the
                # speedup, bf16 cross-entropy is just lost precision, and this
                # control has to stay numerically comparable to the CPU recipe
                out = {k: t.float() for k, t in out.items()}
                loss = compute_losses(out, b, w)["total"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        m = evaluate(net, dl_va, w)
        last = m
        print(f"epoch {ep}/{args.epochs} train_loss={tot / max(nb, 1):.4f} "
              f"val_loss={m['loss_total']:.4f} policy_top1={m['policy_top1']:.3f} "
              f"value_auc={m['value_auc']:.3f} value_ece={m['value_ece']:.3f} "
              f"opp_top1={m['opp_top1']:.3f} reveal_top1={m['reveal_top1']:.3f} "
              f"lr={sched.get_last_lr()[0]:.2e} {time.time() - t0:.1f}s")
        torch.save({"model": net.state_dict(), "vocab_sizes": vocab_sizes(),
                    "epoch": ep, "args": vars(args), "val": m}, ckpt_path)
        if args.save_per_epoch:
            # the BC control needs EVERY epoch's checkpoint, not just the last:
            # the question it answers is "does more BC training help, and where
            # does it stop helping", which is a curve, not a point.
            shutil.copyfile(ckpt_path, os.path.join(args.out, f"ckpt_ep{ep}.pt"))
            with open(os.path.join(args.out, f"val_ep{ep}.json"), "w") as f:
                json.dump({"epoch": ep, "train_loss": tot / max(nb, 1), **m}, f, indent=1)
    print(f"checkpoint: {ckpt_path}")
    return last


# --------------------------------------------------------------- RL -------
# RL_LOOP_SPEC.md, locked with Sally 2026-08-11. These are NOT --lr/--batch-size:
# the RL pass has one correct configuration and a caller that silently inherited
# the BC defaults (lr 3e-4, batch 64) would run a different algorithm than the
# one the canaries signed off on.
RL_LR, RL_BATCH, RL_CLIP = 1e-4, 512, 1.0
RL_W_ENTROPY, RL_W_OPP, RL_W_REVEAL = 0.01, 0.15, 0.10


def resolve_device(spec: str) -> "torch.device":
    """'auto'|'cpu'|'cuda' -> a concrete device. One implementation for both
    training paths, so `--device cuda` cannot mean different things in BC and RL."""
    if spec == "auto":
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(spec)


def autocast_ctx(device, enabled: bool):
    """bf16 autocast, or a no-op. bf16 needs no GradScaler (unlike fp16): its
    exponent range matches fp32, so gradients do not underflow and the loss
    stays numerically comparable to the CPU run -- which is what makes a GPU
    control experiment comparable to the CPU one at all."""
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def _opt_state_to(opt, device) -> None:
    """Move optimizer state onto `device` after a resume.

    torch.load(map_location='cpu') leaves Adam's exp_avg/exp_avg_sq on the CPU
    while the params live on the GPU, and the first step() then raises a device
    mismatch -- a resume that only fails ON the GPU is the worst kind."""
    for st in opt.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device)


def train_rl(args) -> Dict[str, float]:
    """ONE advantage-weighted policy-gradient pass. Terminal win is the only reward.

    Per row (state s, action a taken, terminal result z):
        adv  = z - sigmoid(V(s)), DETACHED -- the baseline must not receive the
               policy gradient, or the value head learns to cancel it
        loss = CE(policy, a) * adv        (adv < 0 pushes the action's prob DOWN)
             + BCE(V(s), z)
             - 0.01 * H(masked policy)    entropy bonus, the anti-collapse term
             + 0.15 * CE(opp) + 0.10 * CE(reveal)   aux heads as regularizers

    One pass, small lr: on-policy, so there are no importance ratios to correct
    and nothing to clip. Rows without a terminal label or without a legal action
    carry no learning signal and are discarded (counted, never silently zeroed).
    """
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    # from_shards, not read_shards+RowDataset: parsed rows cost ~14 GB per
    # million as dicts, and an iteration batch is ~1.7M rows. Encoding
    # shard-by-shard peaks at one shard instead of the whole corpus.
    ds = RowDataset.from_shards(args.shards, jobs=max(1, args.num_workers or 1))
    n_all = len(ds)
    usable = (ds.data["win"] >= 0) & (ds.data["action"] >= 0)
    ds.data = {k: v[usable] for k, v in ds.data.items()}
    n_used, n_disc = len(ds), n_all - int(usable.sum())
    print(f"rl rows: {n_all} total, {n_used} usable, {n_disc} discarded", flush=True)
    if not n_used:
        raise SystemExit("no usable RL rows (need win label + legal action)")

    device = resolve_device(args.device)
    print(f"device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
          + (" bf16" if args.bf16 else ""), flush=True)
    net = TrueStateNet()
    if args.init:
        blob = torch.load(args.init, map_location="cpu", weights_only=False)
        net.load_state_dict(blob.get("model", blob.get("state_dict", blob)))
        print(f"warm start from {args.init}", flush=True)
    net = net.to(device)
    net.train()
    before = torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()
    rl_lr = getattr(args, "rl_lr", None) or RL_LR
    opt = torch.optim.AdamW(net.parameters(), lr=rl_lr, weight_decay=args.wd)

    # ---- KL holdout. States the update never sees, so KL(new||old) measures
    # how far the POLICY moved rather than how well it memorised these rows.
    # ~10k of ~450k is 2% -- cheap enough that it costs nothing real.
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n_used, generator=g)
    n_hold = min(args.kl_states, max(0, n_used // 10))
    hold_idx, train_idx = perm[:n_hold], perm[n_hold:]
    hold = {k: v[hold_idx] for k, v in ds.data.items()} if n_hold else None
    ds.data = {k: v[train_idx] for k, v in ds.data.items()}

    old_logp = None
    if hold is not None:
        with torch.no_grad():
            oh = {k: v.to(device) for k, v in hold.items()}
            o = net(oh["ids"], oh["num"], oh["ttype"], oh["active_us"], oh["legal"])
            old_logp = F.log_softmax(o["policy"].float(), dim=-1).cpu()
        print(f"KL holdout: {n_hold} states", flush=True)

    dl = DataLoader(ds, batch_size=RL_BATCH, shuffle=True, num_workers=0,
                    pin_memory=(device.type == "cuda"))
    acc = {k: 0.0 for k in ("pg", "value", "entropy", "adv", "opp", "reveal", "total")}
    vp: List[float] = []
    vy: List[float] = []
    nb = 0

    # Checkpoint-resume. The trainer is the loop's worst reclaim exposure: it is
    # a single box, every gen box waits on it, and a loss part-way through costs
    # the whole pass. torch.manual_seed is set above and the DataLoader order is
    # therefore reproducible, so replaying to `start_batch` and skipping is
    # exactly equivalent to having continued.
    resume_path = os.path.join(args.out, "resume.pt")
    start_batch = 0
    os.makedirs(args.out, exist_ok=True)
    if args.resume and os.path.exists(resume_path):
        r = torch.load(resume_path, map_location="cpu", weights_only=False)
        net.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        _opt_state_to(opt, device)
        start_batch, acc, nb = r["batch"] + 1, r["acc"], r["nb"]
        vp, vy = r["vp"], r["vy"]
        print(f"RESUMED from batch {start_batch} of {len(dl)}", flush=True)

    for bi, b in enumerate(dl):
        if bi < start_batch:
            continue
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with autocast_ctx(device, args.bf16):
            out = net(b["ids"], b["num"], b["ttype"], b["active_us"], b["legal"])
            logp = F.log_softmax(out["policy"].float(), dim=-1)
            # zero the illegal slots explicitly: their prob is exactly 0 and their
            # log-prob ~-1e9, and 0 * -1e9 is only accidentally finite
            ent = -(logp.exp() * logp).masked_fill(~b["legal"], 0.0).sum(-1)
            ce = F.nll_loss(logp, b["action"], reduction="none")
            v, z = out["value"].float(), b["win"]
            adv = z - torch.sigmoid(v).detach()
            L_pg = (ce * adv).mean()
            L_val = F.binary_cross_entropy_with_logits(v, z)
            L_opp = F.cross_entropy(out["opp"].float(), b["opp"], ignore_index=-100)
            rev, tgt = out["reveal"].float(), b["reveal"]
            L_rev = F.cross_entropy(rev.reshape(-1, rev.size(-1)), tgt.reshape(-1),
                                    ignore_index=-100) if (tgt >= 0).any() \
                else torch.zeros((), dtype=rev.dtype, device=device)
            loss = (L_pg + L_val - RL_W_ENTROPY * ent.mean()
                    + RL_W_OPP * L_opp + RL_W_REVEAL * L_rev)
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite RL loss at batch {bi}: {float(loss)}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), RL_CLIP)
        opt.step()
        for k, val in (("pg", L_pg), ("value", L_val), ("entropy", ent.mean()),
                       ("adv", adv.mean()), ("opp", L_opp), ("reveal", L_rev),
                       ("total", loss)):
            acc[k] += float(val.detach())
        nb += 1
        vp += torch.sigmoid(v).detach().tolist()
        vy += z.tolist()
        if bi % 20 == 0:
            print(f"  rl batch {bi}/{len(dl)} loss={float(loss.detach()):.4f} "
                  f"H={float(ent.mean().detach()):.4f}", flush=True)
        if args.resume and (bi + 1) % args.resume_every == 0:
            tmp = resume_path + ".tmp"       # atomic: a torn resume.pt is worse
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                        "batch": bi, "acc": acc, "nb": nb, "vp": vp, "vy": vy},
                       tmp)
            os.replace(tmp, resume_path)

    # ---- KL(new||old) on the holdout, and the ONLY-DECREASE lr controller.
    # Only-decrease on purpose: a controller that can raise lr can oscillate,
    # and the one thing this run cannot afford is an update that overshoots
    # while nobody is watching. It ratchets down and stays down.
    kl = float("nan")
    if hold is not None and old_logp is not None:
        with torch.no_grad():
            oh = {k: v.to(device) for k, v in hold.items()}
            o = net(oh["ids"], oh["num"], oh["ttype"], oh["active_us"], oh["legal"])
            new_logp = F.log_softmax(o["policy"].float(), dim=-1).cpu()
            legal = hold["legal"]
            p_new = new_logp.exp()
            kl_per = (p_new * (new_logp - old_logp)).masked_fill(~legal, 0.0).sum(-1)
            kl = float(kl_per.mean())
    next_lr = rl_lr
    kl_decision = "hold"
    if math.isfinite(kl) and kl > args.kl_target:
        next_lr = max(rl_lr / 2.0, args.lr_floor)
        kl_decision = f"halve ({rl_lr:.2g} -> {next_lr:.2g})"
    next_lr = min(next_lr, rl_lr)            # NEVER above the current seed
    kl_alarm = bool(math.isfinite(kl) and kl > args.kl_alarm)
    print(f"KL(new||old)={kl:.5f} target={args.kl_target} -> lr {kl_decision}"
          + ("  *** KL ALARM ***" if kl_alarm else ""), flush=True)

    after = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    delta = after - before
    m = {
        "rows_total": n_all, "rows_used": n_used, "rows_discarded": n_disc,
        "batches": nb, "batch_size": RL_BATCH, "lr": rl_lr,
        "loss_pg": acc["pg"] / max(nb, 1),
        "loss_value_bce": acc["value"] / max(nb, 1),
        "loss_opp": acc["opp"] / max(nb, 1),
        "loss_reveal": acc["reveal"] / max(nb, 1),
        "loss_total": acc["total"] / max(nb, 1),
        "policy_entropy": acc["entropy"] / max(nb, 1),
        "mean_adv": acc["adv"] / max(nb, 1),
        "kl_new_old": kl, "kl_states": n_hold, "kl_target": args.kl_target,
        "kl_alarm": kl_alarm, "lr_next": next_lr, "lr_decision": kl_decision,
        "value_auc": auc(vp, vy), "value_ece": ece(vp, vy),
        "param_delta_l2": float(delta.norm()),
        "param_delta_max": float(delta.abs().max()),
        "param_l2": float(before.norm()),
        "init": args.init, "shards": args.shards,
        "train_wall_s": round(time.time() - t0, 1),
    }
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    torch.save({"model": net.state_dict(), "vocab_sizes": vocab_sizes(),
                "epoch": 1, "args": vars(args), "rl": m}, ckpt_path)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    print("RL_METRICS " + json.dumps(m), flush=True)
    print(f"checkpoint: {ckpt_path}")
    return m


# ------------------------------------------------------------- selftest ---
def _sample_names(k, table, rng):
    names = [n for n in table if not n.startswith("<")]
    return rng.sample(names, k)


def make_synthetic_farm(farm_dir: str, n_rows: int = 200, seed: int = 0) -> None:
    """Write a schema-valid synthetic farm dir (raw rows + manifest + teams.json).

    Signal is deliberately learnable: the teacher attacks (slot 0) when our
    active HP beats theirs and otherwise switches; the winner is the side with
    more total HP.  Loss must fall if the pipeline is wired correctly.
    """
    rng = random.Random(seed)
    v = load_vocab()
    sp_all = [s for s in v["species"] if not s.startswith("<")]
    mv_all = [s for s in v["moves"] if not s.startswith("<")]
    it_all = [s for s in v["items"] if not s.startswith("<")]
    ab_all = [s for s in v["abilities"] if not s.startswith("<")]
    te_all = [s for s in v["tera"] if not s.startswith("<")]
    os.makedirs(farm_dir, exist_ok=True)
    man = open(os.path.join(farm_dir, "manifest.jsonl"), "w")
    teams_all = {}
    written = 0
    g = 0
    while written < n_rows:
        gid = f"synth-{g:04d}"
        g += 1
        teams = {s: rng.sample(sp_all, 6) for s in ("p1", "p2")}
        teams_all[gid] = teams
        hp = {s: [1.0] * 6 for s in ("p1", "p2")}
        n_turns = rng.randint(3, 8)
        files = {s: open(os.path.join(farm_dir, f"{gid}.{s}.rows.jsonl"), "w")
                 for s in ("p1", "p2")}
        for turn in range(1, n_turns + 1):
            for side in ("p1", "p2"):
                other = "p2" if side == "p1" else "p1"
                for i in range(6):
                    hp[side][i] = max(0.0, hp[side][i] - rng.random() * 0.12)
                us = [_syn_us(teams[side][i], hp[side][i], i == 0, rng, mv_all,
                              it_all, ab_all, te_all) for i in range(6)]
                n_seen = rng.randint(1, 6)
                them = [_syn_them(teams[other][i], hp[other][i], i == 0, rng, mv_all,
                                  it_all, ab_all, te_all) for i in range(n_seen)]
                legal = [True] * 4 + [False] * 4 + [True] * 5 + [False, False]
                slot = 0 if hp[side][0] >= hp[other][0] else 8 + rng.randrange(5)
                name = (us[0]["moves"][0]["name"] if slot < 4
                        else teams[side][min(slot - 8 + 1, 5)])
                row = {
                    "game_id": gid, "turn": turn, "side": side,
                    "request_type": "normal",
                    "action": {"slot": slot, "name": name},
                    "legal_mask": legal, "win": None, "opp_action": None,
                    "us": us, "them": them,
                    "them_unrevealed_count": 6 - n_seen,
                    "field": {"hazards_us": {"stealthrock": rng.randint(0, 1), "spikes": 0,
                                             "toxicspikes": 0, "stickyweb": 0},
                              "hazards_them": {"stealthrock": 0, "spikes": rng.randint(0, 3),
                                               "toxicspikes": 0, "stickyweb": 0},
                              "screens_us": {"reflect": False, "reflect_turns": 0,
                                             "lightscreen": False, "lightscreen_turns": 0,
                                             "auroraveil": False, "auroraveil_turns": 0},
                              "screens_them": {"reflect": False, "reflect_turns": 0,
                                               "lightscreen": False, "lightscreen_turns": 0,
                                               "auroraveil": False, "auroraveil_turns": 0},
                              "weather": rng.choice([None, "sun", "rain", "sand", "snow"]),
                              "weather_turns": rng.randint(0, 5), "terrain": None,
                              "terrain_turns": None, "trick_room_turns": None,
                              "gravity": False},
                    "pending": {"wish_us": None, "wish_them": None,
                                "futuresight_us": None, "futuresight_them": None},
                    "tera_available_us": True, "tera_available_them": True,
                    "last_actions": [{"side": side, "name": rng.choice(mv_all)}],
                    "elo_bucket": None,
                }
                files[side].write(json.dumps(row) + "\n")
                written += 1
        for f in files.values():
            f.close()
        winner = "p1" if sum(hp["p1"]) >= sum(hp["p2"]) else "p2"
        man.write(json.dumps({"game_id": gid, "winner": winner, "source": "local"}) + "\n")
    man.close()
    with open(os.path.join(farm_dir, "teams.json"), "w") as f:
        json.dump(teams_all, f)


def _syn_us(species, hp, active, rng, mv, it, ab, te):
    return {"species": species, "level": rng.choice([80, 84, 88]), "hp_pct": hp * 100,
            "status": rng.choice([None, None, None, "brn", "par"]),
            "sleep_turns": 0, "toxic_count": 0,
            "stats": {"atk": rng.randint(120, 320), "def": rng.randint(120, 320),
                      "spa": rng.randint(120, 320), "spd": rng.randint(120, 320),
                      "spe": rng.randint(120, 340)},
            "boosts": {k: rng.randint(-1, 1) for k in
                       ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]},
            "moves": [{"name": m, "pp": rng.randint(0, 32), "disabled": False}
                      for m in rng.sample(mv, 4)],
            "item": rng.choice(it), "ability": rng.choice(ab),
            "tera_type": rng.choice(te), "tera_used": False, "active": active,
            "volatiles": [], "sub_hp": None, "encore_turns": None, "taunt_turns": None,
            "locked_move": None, "rage_fist_hits": 0, "slow_start_turns": None,
            "revealed": {"moves": [rng.random() < 0.5 for _ in range(4)],
                         "item": False, "ability": rng.random() < 0.5, "tera": False}}


def _syn_them(species, hp, active, rng, mv, it, ab, te):
    k = rng.randint(0, 4)
    return {"species": species, "level": rng.choice([80, 84, 88]), "gender": "N",
            "hp_pct": hp * 100, "status": None,
            "boosts": {k2: 0 for k2 in
                       ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]},
            "revealed_moves": [{"name": m, "pp_min_used": rng.randint(0, 5)}
                               for m in rng.sample(mv, k)],
            "item": rng.choice(["UNKNOWN", "KNOWN_ABSENT", rng.choice(it)]),
            "ability": rng.choice(["UNKNOWN", rng.choice(ab)]),
            "tera_type": None, "volatiles": [], "sub_up": False, "active": active,
            "stat_bands": {"hp": [200, 340], "atk": [100, 300], "spe": [100, 320]},
            "candidates": {"n": rng.randint(1, 40),
                           "top": [{"sig": "84,%s,%s,%s,%s,%s,%s,%s"
                                    % (rng.choice(it), rng.choice(ab), *rng.sample(mv, 4),
                                       rng.choice(te)),
                                    "w": rng.random()} for _ in range(3)]}}


def selftest(args) -> None:
    import harvest
    tmp = tempfile.mkdtemp(prefix="truestate-selftest-")
    farm, shards = os.path.join(tmp, "farm"), os.path.join(tmp, "shards")
    make_synthetic_farm(farm, n_rows=args.selftest_rows, seed=args.seed)
    stats = harvest.harvest(farm, shards)
    print("harvest stats: " + json.dumps(stats))
    sample = read_shards(shards)[0]
    enc = encode_row(sample)
    print("tensorized: " + json.dumps({k: list(v.shape) for k, v in enc.items()}))
    assert sample["win"] in (0, 1) and sample["opp_action"] is not None
    assert sample["reveal_species"] is not None
    args.shards = shards
    args.out = args.out if args.out != "runs/default" else os.path.join(tmp, "run")
    args.epochs = args.epochs if args.epochs != 10 else 2
    args.val_pct = args.val_pct if args.val_pct != 5 else 20   # real held-out set on 200 rows
    train(args)
    ck = os.path.join(args.out, "ckpt.pt")
    blob = torch.load(ck, weights_only=False)
    net = TrueStateNet()
    net.load_state_dict(blob["model"])
    net.eval()
    b = next(iter(DataLoader(RowDataset(read_shards(shards)[:4]), batch_size=4)))
    with torch.no_grad():
        p, val = net.act(b["ids"], b["num"], b["ttype"], b["active_us"], b["legal"])
    ok = torch.allclose(p.sum(-1), torch.ones(p.size(0)), atol=1e-4)
    illegal = float((p * (~b["legal"])).max())
    print(f"reloaded {ck} ({os.path.getsize(ck) / 1e6:.1f} MB) epoch={blob['epoch']} "
          f"probs_sum_to_1={ok} max_illegal_prob={illegal:.2e} "
          f"value_range=[{float(val.min()):.3f},{float(val.max()):.3f}]")
    # ---- device-neutrality + bf16 plumbing. There is no GPU here, so this
    # asserts the CONTRACT the GPU path depends on: one device resolver used by
    # both trainers, every parameter on the resolved device, batches moved to
    # it, and a bf16 autocast pass that still produces finite fp32 losses.
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")
    rl_args = parse_args([
        "--rl", "--shards", shards, "--out", os.path.join(tmp, "rl"),
        "--init", ck, "--device", "cpu", "--bf16", "--threads", "2",
    ])
    m = train_rl(rl_args)
    assert all(math.isfinite(m[k]) for k in
               ("loss_total", "loss_pg", "loss_value_bce", "policy_entropy")), m
    rl_ck = os.path.join(tmp, "rl", "ckpt.pt")
    rl_net = TrueStateNet()
    rl_net.load_state_dict(torch.load(rl_ck, weights_only=False)["model"])
    dev = resolve_device("cpu")
    rl_net = rl_net.to(dev)
    assert all(p.device.type == dev.type for p in rl_net.parameters())
    assert m["param_delta_l2"] > 0, "RL pass changed nothing"
    print(f"rl+bf16 on {dev}: loss={m['loss_total']:.4f} "
          f"H={m['policy_entropy']:.4f} delta={m['param_delta_l2']:.4f}")
    print("SELFTEST OK")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=None, help="dir of shard-*.jsonl.gz (or a glob)")
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--val-pct", type=int, default=5)
    ap.add_argument("--val-dir", default=None,
                    help="dir of shard-*.jsonl.gz used verbatim as the val set "
                         "(all --shards rows become train; --val-pct ignored)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--bf16", action="store_true",
                    help="bf16 autocast for the forward/backward matmuls; losses "
                         "stay fp32. No GradScaler needed (bf16 has fp32 range).")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader workers for row encoding (0 = in-process). "
                         "Set to ~half the box's vCPUs on a big training box.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-policy", type=float, default=1.0)
    ap.add_argument("--w-value", type=float, default=1.0)
    ap.add_argument("--w-opp", type=float, default=0.3)
    ap.add_argument("--w-reveal", type=float, default=0.2)
    ap.add_argument("--init", default=None,
                    help="checkpoint to warm start from (required by --rl in "
                         "practice: RL fine-tunes the BC net, it does not "
                         "bootstrap a policy from noise)")
    ap.add_argument("--kl-states", type=int, default=10000,
                    help="held-out states for KL(new||old) telemetry")
    ap.add_argument("--kl-target", type=float, default=0.05,
                    help="KL above this halves the lr for the NEXT iteration")
    ap.add_argument("--kl-alarm", type=float, default=0.10,
                    help="KL above this raises a hard alarm")
    ap.add_argument("--lr-floor", type=float, default=5e-6)
    ap.add_argument("--rl-lr", type=float, default=None,
                    help="override the RL learning rate (default 1e-4). Used by "
                         "the lr A/B; everything else about --rl is fixed.")
    ap.add_argument("--resume", action="store_true",
                    help="checkpoint model+optimizer every --resume-every "
                         "batches into <out>/resume.pt and continue from it if "
                         "present (survives a trainer reclaim)")
    ap.add_argument("--resume-every", type=int, default=500)
    ap.add_argument("--rl", action="store_true",
                    help="one advantage-weighted policy-gradient pass over "
                         "--shards; see RL_LOOP_SPEC.md. Uses its own fixed "
                         "lr/batch (1e-4 / 512), NOT --lr/--batch-size.")
    ap.add_argument("--save-per-epoch", action="store_true",
                    help="also write ckpt_ep<N>.pt + val_ep<N>.json each epoch")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-rows", type=int, default=200)
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.selftest:
        selftest(a)
    else:
        if not a.shards:
            raise SystemExit("--shards required (or use --selftest)")
        train_rl(a) if a.rl else train(a)
