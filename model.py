"""model.py -- set-transformer over the 13 true-state tokens.

d_model 192, 4 layers, 4 heads.  Heads: policy(15, masked softmax),
value(sigmoid), opp_action(16 = 15 + UNKNOWN), reveal(species softmax per
unrevealed opponent slot, maskable).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorize import (ID_SLOTS, IDX_ABILITY, IDX_CABIL, IDX_CITEM, IDX_CMOVE0,
                       IDX_ITEM, IDX_MOVE0, IDX_SPECIES, IDX_TERA, N_ACTIONS,
                       NUM_F, N_TOKENS, US_SLOTS, vocab_sizes)

D_SPECIES, D_MOVE, D_ITEM, D_ABIL, D_TERA = 48, 32, 24, 24, 16
SWITCH_SLOTS = list(range(8, 13))          # 5 policy slots, party-indexed
N_NON_SWITCH = N_ACTIONS - len(SWITCH_SLOTS)   # 10: 4 moves, 4 tera, struggle, recharge


class TrueStateNet(nn.Module):
    def __init__(self, sizes=None, d_model=192, n_layers=4, n_heads=4,
                 d_ff=1536, dropout=0.1):
        super().__init__()
        s = sizes or vocab_sizes()
        self.n_species = s["species"]
        self.emb_species = nn.Embedding(s["species"], D_SPECIES, padding_idx=0)
        self.emb_move = nn.Embedding(s["moves"], D_MOVE, padding_idx=0)
        self.emb_item = nn.Embedding(s["items"], D_ITEM, padding_idx=0)
        self.emb_abil = nn.Embedding(s["abilities"], D_ABIL, padding_idx=0)
        self.emb_tera = nn.Embedding(s["tera"], D_TERA, padding_idx=0)
        self.emb_type = nn.Embedding(3, d_model)

        d_in = D_SPECIES + D_ABIL + D_ITEM + D_TERA + 4 * D_MOVE \
            + D_ITEM + D_ABIL + 4 * D_MOVE + NUM_F
        self.proj = nn.Linear(d_in, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model),
                                         enable_nested_tensor=False)

        h = d_model
        self.head_nonswitch = nn.Sequential(
            nn.Linear(2 * d_model, h), nn.GELU(), nn.Linear(h, N_NON_SWITCH))
        self.head_switch = nn.Sequential(
            nn.Linear(2 * d_model, h), nn.GELU(), nn.Linear(h, 1))
        self.head_value = nn.Sequential(
            nn.Linear(d_model, h), nn.GELU(), nn.Linear(h, 1))
        self.head_opp = nn.Sequential(
            nn.Linear(d_model, h), nn.GELU(), nn.Linear(h, N_ACTIONS + 1))
        self.reveal_slot = nn.Embedding(6, d_model)
        self.head_reveal = nn.Linear(d_model, s["species"])

    # ------------------------------------------------------------------
    def encode(self, ids, num, ttype):
        e = torch.cat([
            self.emb_species(ids[..., IDX_SPECIES]),
            self.emb_abil(ids[..., IDX_ABILITY]),
            self.emb_item(ids[..., IDX_ITEM]),
            self.emb_tera(ids[..., IDX_TERA]),
            self.emb_move(ids[..., IDX_MOVE0:IDX_MOVE0 + 4]).flatten(-2),
            self.emb_item(ids[..., IDX_CITEM]),
            self.emb_abil(ids[..., IDX_CABIL]),
            self.emb_move(ids[..., IDX_CMOVE0:IDX_CMOVE0 + 4]).flatten(-2),
            num,
        ], dim=-1)
        x = self.proj(e) + self.emb_type(ttype)
        return self.enc(x)                       # (B, 13, d)

    def forward(self, ids, num, ttype, active_us, legal=None):
        h = self.encode(ids, num, ttype)
        pooled = h.mean(dim=1)
        act = h[torch.arange(h.size(0), device=h.device), active_us]   # active us mon
        ctx = torch.cat([act, pooled], dim=-1)

        non_switch = self.head_nonswitch(ctx)                          # (B, 10)
        us = h[:, :US_SLOTS]                                           # (B, 6, d)
        # Policy slots 8-12 are the five NON-ACTIVE party members in party
        # order (fp/infostate.py build_legal_mask: switch_slots[party_index]
        # = 8 + k over sorted non-active indexes). Taking us[:, :5] instead
        # pointed every switch logit at the wrong mon whenever the active was
        # not party index 1 — and made party index 6 unreachable entirely.
        B = h.size(0)
        idx = torch.arange(US_SLOTS, device=h.device).expand(B, US_SLOTS)
        keep = idx != active_us.unsqueeze(1)
        sw_idx = idx[keep].view(B, US_SLOTS - 1)                       # (B, 5)
        us_sw = torch.gather(us, 1, sw_idx.unsqueeze(-1).expand(-1, -1, us.size(-1)))
        sw_ctx = torch.cat([us_sw,
                            pooled.unsqueeze(1).expand(-1, len(SWITCH_SLOTS), -1)], dim=-1)
        switch = self.head_switch(sw_ctx).squeeze(-1)                  # (B, 5)

        policy = torch.empty(h.size(0), N_ACTIONS, device=h.device, dtype=non_switch.dtype)
        policy[:, 0:8] = non_switch[:, 0:8]
        policy[:, 8:13] = switch
        policy[:, 13:15] = non_switch[:, 8:10]
        if legal is not None:
            # -1e9, not finfo.min/4 (-8.5e37): both give an illegal action ~0
            # probability, but the near-overflow value makes any numeric slip
            # explode instead of degrade, and it is what turned a handful of
            # bad labels into train_loss=3.4e33. -1e9 stays exactly-zero after
            # softmax in fp32 while keeping every intermediate finite.
            policy = policy.masked_fill(~legal, -1e9)

        value = self.head_value(pooled).squeeze(-1)                    # logit
        opp = self.head_opp(pooled)
        rev = self.head_reveal(pooled.unsqueeze(1) + self.reveal_slot.weight.unsqueeze(0))
        return {"policy": policy, "value": value, "opp": opp, "reveal": rev}

    def act(self, ids, num, ttype, active_us, legal):
        """Inference convenience: masked policy probs + P(win)."""
        out = self.forward(ids, num, ttype, active_us, legal)
        return F.softmax(out["policy"], dim=-1), torch.sigmoid(out["value"])


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    net = TrueStateNet()
    n = param_count(net)
    print(f"params: {n:,}  ({n / 1e6:.2f}M)")
    for name, mod in [("embeddings", [net.emb_species, net.emb_move, net.emb_item,
                                      net.emb_abil, net.emb_tera, net.emb_type]),
                      ("proj", [net.proj]), ("encoder", [net.enc]),
                      ("heads", [net.head_nonswitch, net.head_switch, net.head_value,
                                 net.head_opp, net.head_reveal, net.reveal_slot])]:
        print(f"  {name:11s} {sum(param_count(x) for x in mod):>10,}")
    B = 3
    ids = torch.randint(0, 5, (B, N_TOKENS, ID_SLOTS))
    num = torch.randn(B, N_TOKENS, NUM_F)
    tt = torch.tensor([[0] * 6 + [1] * 6 + [2]] * B)
    legal = torch.ones(B, N_ACTIONS, dtype=torch.bool)
    o = net(ids, num, tt, torch.zeros(B, dtype=torch.long), legal)
    print({k: tuple(v.shape) for k, v in o.items()})
