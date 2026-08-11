"""tensorize.py -- v1 schema row -> fixed tensors for the true-state net.

13 tokens: 6 us + 6 them (incl. UNKNOWN/PAD placeholders) + 1 global.
Each token = ID_SLOTS categorical ids (embedded in model.py) + NUM_F numeric
features (normalized here).  Vocab is built deterministically from
foul-play's randbats signature cache and persisted to truestate/vocab.json.

Run `python tensorize.py --build-vocab` to (re)write vocab.json.
"""

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB_PATH = os.path.join(HERE, "vocab.json")
SETS_CACHE = os.path.join(
    os.path.dirname(HERE), "foul-play", "data", "pkmn_sets_cache", "gen9randombattle.json"
)

# ---------------------------------------------------------------- layout ---
N_TOKENS = 13
US_SLOTS = 6
THEM_SLOTS = 6
NUM_F = 64
# id slots: species, ability, item, tera, move0..3, cand_item, cand_ability,
#           cand_move0..3   (global token reuses move slots for last actions)
ID_SLOTS = 14
IDX_SPECIES, IDX_ABILITY, IDX_ITEM, IDX_TERA = 0, 1, 2, 3
IDX_MOVE0 = 4          # 4..7
IDX_CITEM, IDX_CABIL = 8, 9
IDX_CMOVE0 = 10        # 10..13
N_ACTIONS = 15

PAD, UNK = 0, 1
NONE_ID = 2  # items only: KNOWN_ABSENT / no item

STATUSES = ["none", "brn", "par", "slp", "frz", "psn", "tox"]
WEATHERS = ["none", "sun", "rain", "sand", "snow", "harshsunshine", "heavyrain",
            "strongwinds", "other"]
TERRAINS = ["none", "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"]
VOLATILES = ["substitute", "leechseed", "confusion", "taunt", "encore", "torment",
             "disable", "protect", "yawn", "perishsong", "attract", "curse",
             "flashfire", "focusenergy"]
HAZARDS = ["stealthrock", "spikes", "toxicspikes", "stickyweb"]
HAZ_SCALE = [1.0, 3.0, 2.0, 1.0]
SCREENS = ["reflect", "lightscreen", "auroraveil"]

_norm_re = re.compile(r"[^a-z0-9]")


def norm(s: Optional[str]) -> str:
    if s is None:
        return ""
    return _norm_re.sub("", str(s).lower())


# ----------------------------------------------------------------- vocab ---
def build_vocab(sets_cache: str = SETS_CACHE) -> Dict[str, Any]:
    with open(sets_cache) as f:
        cache = json.load(f)
    species, moves, items, abils, teras = set(), set(), set(), set(), set()
    for sp, sigs in cache.items():
        species.add(norm(sp))
        for sig in sigs:
            p = sig.split(",")
            items.add(norm(p[1]))
            abils.add(norm(p[2]))
            teras.add(norm(p[-1]))
            for m in p[3:-1]:
                moves.add(norm(m))
    moves.update({"struggle", "recharge"})
    items.discard("")
    abils.discard("")

    def table(vals, extra):
        out = {"<PAD>": PAD, "<UNK>": UNK}
        for i, e in enumerate(extra):
            out[e] = 2 + i
        for i, v in enumerate(sorted(vals)):
            out[v] = 2 + len(extra) + i
        return out

    return {
        "version": 1,
        "source": os.path.basename(sets_cache),
        "species": table(species, []),
        "moves": table(moves, []),
        "items": table(items, ["<NONE>"]),
        "abilities": table(abils, []),
        "tera": table(teras, []),
        "statuses": STATUSES,
        "volatiles": VOLATILES,
    }


def save_vocab(v: Dict[str, Any], path: str = VOCAB_PATH) -> None:
    with open(path, "w") as f:
        json.dump(v, f, indent=0, sort_keys=True)


_VOCAB: Optional[Dict[str, Any]] = None


def load_vocab(path: str = VOCAB_PATH) -> Dict[str, Any]:
    global _VOCAB
    if _VOCAB is None:
        if not os.path.exists(path):
            save_vocab(build_vocab(), path)
        with open(path) as f:
            _VOCAB = json.load(f)
    return _VOCAB


def vocab_sizes(v=None) -> Dict[str, int]:
    v = v or load_vocab()
    return {k: max(v[k].values()) + 1 for k in ("species", "moves", "items", "abilities", "tera")}


def lookup(tbl: Dict[str, int], name, absent_none=False) -> int:
    if name is None:
        return NONE_ID if absent_none else PAD
    s = norm(name)
    if s == "" or s == "unknown":
        return UNK
    if s == "knownabsent":
        return NONE_ID
    return tbl.get(s, UNK)


# ------------------------------------------------------------- helpers ----
def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _onehot(out: List[float], base: int, options: List[str], value, default_idx=0) -> None:
    v = norm(value) if value is not None else options[default_idx]
    i = options.index(v) if v in options else default_idx
    out[base + i] = 1.0


def _vols(out: List[float], base: int, vols) -> None:
    for v in vols or []:
        n = norm(v)
        if n in VOLATILES:
            out[base + VOLATILES.index(n)] = 1.0


def _boosts(out: List[float], base: int, b) -> None:
    b = b or {}
    for i, k in enumerate(["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]):
        out[base + i] = _f(b.get(k)) / 6.0


def _hp_pct(x) -> float:
    v = _f(x)
    return v / 100.0 if v > 1.0 else v


# ------------------------------------------------------------ us token ----
def _us_token(mon: Optional[dict], vocab, ids: List[int], num: List[float]) -> None:
    if not mon:
        return
    ids[IDX_SPECIES] = lookup(vocab["species"], mon.get("species"))
    ids[IDX_ABILITY] = lookup(vocab["abilities"], mon.get("ability"))
    ids[IDX_ITEM] = lookup(vocab["items"], mon.get("item"), absent_none=True)
    ids[IDX_TERA] = lookup(vocab["tera"], mon.get("tera_type"))
    moves = mon.get("moves") or []
    for i in range(4):
        m = moves[i] if i < len(moves) else None
        if m:
            ids[IDX_MOVE0 + i] = lookup(vocab["moves"], m.get("name"))
            num[26 + i] = min(_f(m.get("pp")), 48.0) / 48.0
            num[30 + i] = 1.0 if m.get("disabled") else 0.0
    hp = _hp_pct(mon.get("hp_pct"))
    num[0] = 1.0
    num[1] = 1.0 if mon.get("active") else 0.0
    num[2] = 1.0 if hp <= 0.0 else 0.0
    num[3] = hp
    num[4] = _f(mon.get("level"), 80.0) / 100.0
    st = mon.get("stats") or {}
    for i, k in enumerate(["atk", "def", "spa", "spd", "spe"]):
        num[5 + i] = _f(st.get(k)) / 500.0
    _boosts(num, 10, mon.get("boosts"))
    _onehot(num, 17, STATUSES, mon.get("status"))
    num[24] = _f(mon.get("sleep_turns")) / 3.0
    num[25] = _f(mon.get("toxic_count")) / 16.0
    num[34] = 1.0 if mon.get("tera_used") else 0.0
    num[35] = 1.0 if mon.get("item") else 0.0
    rev = mon.get("revealed") or {}
    rm = rev.get("moves") or []
    for i in range(4):
        num[36 + i] = 1.0 if (i < len(rm) and rm[i]) else 0.0
    num[40] = 1.0 if rev.get("item") else 0.0
    num[41] = 1.0 if rev.get("ability") else 0.0
    num[42] = 1.0 if rev.get("tera") else 0.0
    sub = mon.get("sub_hp")
    num[43] = _f(sub) / 100.0 if sub is not None else 0.0
    num[44] = 1.0 if sub is not None else 0.0
    num[45] = _f(mon.get("encore_turns")) / 3.0
    num[46] = _f(mon.get("taunt_turns")) / 3.0
    num[47] = 1.0 if mon.get("locked_move") else 0.0
    num[48] = _f(mon.get("rage_fist_hits")) / 6.0
    num[49] = _f(mon.get("slow_start_turns")) / 5.0
    _vols(num, 50, mon.get("volatiles"))


# ---------------------------------------------------------- them token ----
def _them_token(mon: Optional[dict], vocab, ids: List[int], num: List[float]) -> None:
    if not mon:
        # unrevealed / absent slot: species stays <PAD>; flag it as "unknown mon"
        ids[IDX_SPECIES] = PAD
        return
    ids[IDX_SPECIES] = lookup(vocab["species"], mon.get("species"))
    ids[IDX_ABILITY] = lookup(vocab["abilities"], mon.get("ability"))
    ids[IDX_ITEM] = lookup(vocab["items"], mon.get("item"), absent_none=True)
    ids[IDX_TERA] = lookup(vocab["tera"], mon.get("tera_type"))
    rmoves = mon.get("revealed_moves") or []
    seen = set()
    for i in range(4):
        if i < len(rmoves):
            mv = rmoves[i]
            ids[IDX_MOVE0 + i] = lookup(vocab["moves"], mv.get("name"))
            seen.add(norm(mv.get("name")))
            num[22 + i] = min(_f(mv.get("pp_min_used")), 48.0) / 48.0
            num[26 + i] = 1.0
    hp = _hp_pct(mon.get("hp_pct"))
    num[0] = 1.0
    num[1] = 1.0 if mon.get("active") else 0.0
    num[2] = 1.0 if hp <= 0.0 else 0.0
    num[3] = hp
    num[4] = _f(mon.get("level"), 80.0) / 100.0
    _boosts(num, 5, mon.get("boosts"))
    _onehot(num, 12, STATUSES, mon.get("status"))
    g = norm(mon.get("gender"))
    num[19 + (0 if g == "m" else 1 if g == "f" else 2)] = 1.0
    it = norm(mon.get("item")) if mon.get("item") is not None else "knownabsent"
    num[30] = 1.0 if it == "unknown" else 0.0
    num[31] = 1.0 if it == "knownabsent" else 0.0
    num[32] = 1.0 if it not in ("unknown", "knownabsent", "") else 0.0
    num[33] = 1.0 if norm(mon.get("ability")) in ("unknown", "") else 0.0
    num[34] = 1.0 if mon.get("tera_type") else 0.0
    num[36] = 1.0 if mon.get("sub_up") else 0.0
    bands = mon.get("stat_bands")
    if bands:
        for i, k in enumerate(["hp", "atk", "spe"]):
            lo_hi = bands.get(k) or [0, 0]
            num[37 + 2 * i] = _f(lo_hi[0]) / 500.0
            num[38 + 2 * i] = _f(lo_hi[1]) / 500.0
        num[43] = 1.0
    _cands(mon.get("candidates"), seen, vocab, ids, num)
    _vols(num, 50, mon.get("volatiles"))


def _cands(cands, seen, vocab, ids, num) -> None:
    """Fold foul-play's surviving-signature posterior into ids/features."""
    if not cands:
        return
    import math
    num[44] = math.log1p(_f(cands.get("n"))) / 8.0
    mw: Dict[str, float] = {}
    iw: Dict[str, float] = {}
    aw: Dict[str, float] = {}
    tot = 0.0
    for c in cands.get("top") or []:
        w = _f(c.get("w"))
        tot += w
        p = str(c.get("sig", "")).split(",")
        if len(p) < 4:
            continue
        iw[norm(p[1])] = iw.get(norm(p[1]), 0.0) + w
        aw[norm(p[2])] = aw.get(norm(p[2]), 0.0) + w
        for m in p[3:-1]:
            n = norm(m)
            if n and n not in seen:
                mw[n] = mw.get(n, 0.0) + w
    z = tot if tot > 0 else 1.0
    if iw:
        k = max(iw, key=lambda x: (iw[x], x))
        ids[IDX_CITEM] = lookup(vocab["items"], k, absent_none=True)
        num[49] = iw[k] / z
    if aw:
        k = max(aw, key=lambda x: (aw[x], x))
        ids[IDX_CABIL] = lookup(vocab["abilities"], k)
        num[50] = aw[k] / z
    for i, k in enumerate(sorted(mw, key=lambda x: (-mw[x], x))[:4]):
        ids[IDX_CMOVE0 + i] = lookup(vocab["moves"], k)
        num[45 + i] = mw[k] / z


# -------------------------------------------------------- global token ----
def _global_token(row: dict, vocab, ids: List[int], num: List[float]) -> None:
    num[0] = _f(row.get("turn")) / 50.0
    rt = row.get("request_type", "normal")
    for i, name in enumerate(["normal", "forceswitch", "revival"]):
        if norm(rt) == name:
            num[1 + i] = 1.0
    num[4] = 1.0 if row.get("tera_available_us") else 0.0
    num[5] = 1.0 if row.get("tera_available_them") else 0.0
    num[6] = _f(row.get("them_unrevealed_count")) / 6.0
    field = row.get("field") or {}

    def haz(key, base):
        h = {norm(k): v for k, v in (field.get(key) or {}).items()}
        for i, name in enumerate(HAZARDS):
            num[base + i] = _f(h.get(name)) / HAZ_SCALE[i]

    haz("hazards_us", 7)
    haz("hazards_them", 11)

    def scr(key, base):
        s = {norm(k): v for k, v in (field.get(key) or {}).items()}
        for i, name in enumerate(SCREENS):
            on = s.get(name)
            turns = s.get(name + "turns", s.get(name + "_turns"))
            num[base + 2 * i] = 1.0 if on else 0.0
            num[base + 2 * i + 1] = _f(turns) / 5.0

    scr("screens_us", 15)
    scr("screens_them", 21)
    _onehot(num, 27, WEATHERS, field.get("weather"), default_idx=0)
    if field.get("weather") and norm(field["weather"]) not in WEATHERS:
        num[27 + WEATHERS.index("other")] = 1.0
    num[36] = _f(field.get("weather_turns")) / 8.0
    _onehot(num, 37, TERRAINS, field.get("terrain"), default_idx=0)
    num[42] = _f(field.get("terrain_turns")) / 8.0
    num[43] = _f(field.get("trick_room_turns")) / 5.0
    num[44] = 1.0 if field.get("gravity") else 0.0
    pend = row.get("pending") or {}
    for j, key in enumerate(["wish_us", "wish_them"]):
        w = pend.get(key)
        if w:
            num[45 + 2 * j] = _f(w[0]) / 2.0
            num[46 + 2 * j] = _f(w[1]) / 100.0
    num[49] = _f(pend.get("futuresight_us")) / 3.0
    num[50] = _f(pend.get("futuresight_them")) / 3.0
    side = row.get("side")
    for i, la in enumerate((row.get("last_actions") or [])[:3]):
        ids[IDX_MOVE0 + i] = lookup(vocab["moves"], la.get("name"))
        num[51 + i] = 1.0 if la.get("side") == side else 0.0
        num[54 + i] = 1.0


# ------------------------------------------------------------- encoder ----
def active_index(mons, fallback=0) -> int:
    for i, m in enumerate(mons or []):
        if m and m.get("active"):
            return i
    return fallback


def encode_row(row: dict, vocab=None) -> Dict[str, torch.Tensor]:
    """v1 schema row -> tensors. Labels are included when present in the row."""
    vocab = vocab or load_vocab()
    ids = [[PAD] * ID_SLOTS for _ in range(N_TOKENS)]
    num = [[0.0] * NUM_F for _ in range(N_TOKENS)]
    ttype = [0] * US_SLOTS + [1] * THEM_SLOTS + [2]

    us = row.get("us") or []
    for i in range(US_SLOTS):
        _us_token(us[i] if i < len(us) else None, vocab, ids[i], num[i])
    them = row.get("them") or []
    for i in range(THEM_SLOTS):
        _them_token(them[i] if i < len(them) else None, vocab, ids[US_SLOTS + i],
                    num[US_SLOTS + i])
    _global_token(row, vocab, ids[N_TOKENS - 1], num[N_TOKENS - 1])

    legal = (row.get("legal_mask") or [False] * N_ACTIONS)[:N_ACTIONS]
    legal = legal + [False] * (N_ACTIONS - len(legal))

    act = row.get("action") or {}
    action = int(act.get("slot", -100)) if act.get("slot") is not None else -100
    # A row whose chosen slot its OWN mask calls illegal is self-contradictory:
    # the policy head masks that logit to ~-inf, so cross-entropy on it returns
    # ~1e37 and one such row swamps the mean for an entire epoch. Measured at
    # 0.004% of rows (2 in 50,000) -- rare enough to drop, catastrophic to keep:
    # the first real training run reported train_loss=3.4e33 because of them.
    if 0 <= action < N_ACTIONS and not legal[action]:
        action = -100
    win = row.get("win")
    opp = row.get("opp_action")
    if opp is None:
        opp_slot = -100                      # unlabelled -> ignored in loss
    elif opp.get("slot") is None:
        opp_slot = N_ACTIONS                 # explicit UNKNOWN class (16th)
    else:
        opp_slot = int(opp["slot"])

    reveal = [-100] * THEM_SLOTS
    labels = row.get("reveal_species")       # harvester-filled, LOCAL games only
    if labels:
        for i, sp in enumerate(labels[:THEM_SLOTS]):
            reveal[i] = lookup(vocab["species"], sp)

    return {
        "ids": torch.tensor(ids, dtype=torch.long),
        "num": torch.tensor(num, dtype=torch.float32),
        "ttype": torch.tensor(ttype, dtype=torch.long),
        "legal": torch.tensor(legal, dtype=torch.bool),
        "active_us": torch.tensor(active_index(us), dtype=torch.long),
        "action": torch.tensor(action, dtype=torch.long),
        "win": torch.tensor(-1.0 if win is None else float(win), dtype=torch.float32),
        "opp": torch.tensor(opp_slot, dtype=torch.long),
        "reveal": torch.tensor(reveal, dtype=torch.long),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-vocab", action="store_true")
    ap.add_argument("--sets-cache", default=SETS_CACHE)
    a = ap.parse_args()
    if a.build_vocab:
        v = build_vocab(a.sets_cache)
        save_vocab(v)
        print(f"wrote {VOCAB_PATH}: " + ", ".join(f"{k}={n}" for k, n in vocab_sizes(v).items()))
    else:
        print(vocab_sizes())
