# Info-state row schema (v1)

One JSONL row per decision **of one side**. Emitted from inside foul-play by
`foul-play/fp/infostate.py`, hooked into `fp/run_battle.py:async_pick_move` and
enabled with `--emit-infostate-rows <dir>` (`FoulPlayConfig.emit_infostate_rows`).

The bot writes plain, uncompressed `<dir>/<battle_tag>_<side>.rows.jsonl`, one
append per decision. Packing into `shard-NNNN.jsonl.gz` (<=50k rows per shard) is
the **harvester's** job, as is filling `win`, `opp_action` and `elo_bucket`.

Measured on 1367 archived gen9 randbats/blitz games (36,417 rows): ~8.1 KB per
row raw, ~154 B per row at `gzip -9` (51:1), so a full 50k-row shard is ~7.7 MB.
Serialization costs ~1.1 ms per row.

Every field is read off the bot's own battle tracker (`fp/battle.py`, maintained
by `fp/battle_modifier.py`). There is no second protocol parser and there must
never be one.

---

## 1. The row

```jsonc
{
 "game_id": str, "turn": int, "side": "p1"|"p2",
 "request_type": "normal"|"forceswitch"|"revival",
 "action": {"slot": 0-14|null, "name": str|null},   // teacher's choice
 "legal_mask": [15 bools],
 "win": null,                                       // harvester fills 0/1
 "opp_action": null,                                // harvester fills from the other side's same-turn row
 "us":   [6 x us_pokemon],
 "them": [<=6 x them_pokemon],
 "them_unrevealed_count": int,
 "field":   {...},
 "pending": {...},
 "tera_available_us": bool, "tera_available_them": bool,
 "last_actions": [<=3 x {"side": "p1"|"p2", "name": str}],
 "elo_bucket": null
}
```

### 15-slot action space

| slots | meaning |
|---|---|
| 0-3 | moves, indexed by the **tracked active moveset** (`battle.user.active.moves`) |
| 4-7 | the same move terastallized (`4 + move_index`) |
| 8-12 | switches, by **absolute party index** (see below) |
| 13 | Struggle |
| 14 | Recharge |

**Switch slots.** PS keeps the active pokemon at `side.pokemon[0]`: `switchIn`
swaps the incoming pokemon into the outgoing one's position
(`sim/battle-actions.ts:130-133`), and `getRequestData` walks `this.pokemon` in
that order (`sim/side.ts:357`). So the request's party list is
`[active, r1..r5]`, 1-based party index `i` in `2..6` maps to slot `6 + i`, and
the active's own index is masked. `us[]` is emitted in that same absolute party
order, so `us[k]` (k >= 1) is exactly slot `7 + k`.

> **Consumer warning.** The slot number is the *request party index*, which is
> what `/switch N` consumes — and PS reshuffles it every switch. Slot 8 is a
> different pokemon on different turns. Key on `us[k].species`, never on the slot
> alone.

**Struggle / Recharge** are pseudo-moves PS invents for the locked move slot; both
arrive as a single move entry with **no `pp` key**
(`sim/pokemon.ts:970-990`, `:973-977`, `:1109-1111`). Detection mirrors
`fp/battle.py:562-615`. On such a request every move slot 0-7 is illegal and only
13 or 14 is legal.

Mega / Dynamax / Z-moves have no slots in v1 (gen9 randbats does not use them); a
`-mega` decision maps onto the plain move slot.

### legal_mask

Built by `infostate.build_legal_mask` from the request JSON — the server's own
statement of legality — plus the tracked `disabled` flags that
`Battler._initialize_user_active_from_request_json` copies out of that same
request (choice lock, Assault Vest, Taunt, locked move, Encore, Disable).

| request_type | legal |
|---|---|
| `normal` | non-disabled moves (0-3); their tera twins (4-7) iff `canTerastallize`; switches to living non-active party members unless `active[0].trapped`; 13/14 on the corresponding pseudo-move request |
| `forceswitch` | switches to living non-active party members only |
| `revival` | switches to **fainted** party members only (`sim/side.ts:958-968`: under Revival Blessing the target must be fainted) |

`request_type` is `revival` when the request carries `forceSwitch` **and** any
party entry has `reviving: true` (PS sets it while a Revival Blessing slot
condition is pending, `sim/pokemon.ts:1189`).

---

## 2. `us[]` — 6 entries, absolute party order

| field | source |
|---|---|
| `species` | `Pokemon.name` |
| `level` | `Pokemon.level` |
| `hp_pct` | `hp / max_hp`, **fraction in [0,1]** (exact on our side: the request's `condition` is `hp/maxhp`) |
| `status` | `Pokemon.status` |
| `sleep_turns` | `Pokemon.sleep_turns` |
| `toxic_count` | `Battler.side_conditions["toxic_count"]` for the **active**, 0 for reserves (see gap G7) |
| `stats` | `Pokemon.stats` -> `{atk,def,spa,spd,spe}` |
| `boosts` | `Pokemon.boosts` -> `{atk,def,spa,spd,spe,accuracy,evasion}` |
| `moves` | `Pokemon.moves` -> `[{name, pp: current_pp, disabled}]`, **padded to 4 with `null`** |
| `item` | `Pokemon.item` (`null` = no item; our own item is always in the request) |
| `ability` | `Pokemon.ability` |
| `tera_type` | `Pokemon.tera_type` |
| `tera_used` | `Pokemon.terastallized` |
| `volatiles` | `sorted(Pokemon.volatile_statuses)` |
| `sub_hp` | `Pokemon.substitute_health` or `null` |
| `encore_turns` | `volatile_status_durations["encore"]` if `encore` is up, else `null` |
| `taunt_turns` | `volatile_status_durations["taunt"]` if `taunt` is up, else `null` |
| `locked_move` | `Battler.last_used_move.move` when `lockedmove` is up, else `null` |
| `rage_fist_hits` | `Pokemon.times_attacked` |
| `slow_start_turns` | `volatile_status_durations["slowstart"]` if `slowstart` is up, else `null` |
| `revealed` | what the OPPONENT has seen — see gaps G1-G3 |

---

## 3. `them[]` — revealed opponent pokemon only

| field | source |
|---|---|
| `species`, `level` | `Pokemon.name` / `.level` |
| `gender` | **always `null`** (gap G4) |
| `hp_pct` | `hp / max_hp` — percentage-derived, so an estimate (gap G6) |
| `status`, `boosts`, `volatiles` | tracker attributes, same as `us[]` |
| `revealed_moves` | `[{name, pp_min_used: max_pp - current_pp}]` for every move `battle_modifier` has observed |
| `item` | `"UNKNOWN"` when `item == constants.UNKNOWN_ITEM`, `"KNOWN_ABSENT"` when `item is None` (knocked off / consumed), else the item id |
| `ability` | `"UNKNOWN"` when unknown, else the ability id |
| `tera_type` | `Pokemon.tera_type` (`null` until terastallization reveals it) |
| `sub_up` | `substitute_health > 0` |
| `stat_bands` | min/max of hp/atk/spe over the surviving candidate sets |
| `candidates` | `{"n": <surviving count>, "top": [<=5 x {"sig","w"}]}` |

`them_unrevealed_count = 6 - len(them)`.

### candidates / stat_bands

Both come from foul-play's **existing** set machinery:
`RandomBattleTeamDatasets.get_all_remaining_sets(pkmn)`
(`data/pkmn_sets.py:810`), i.e. the `data/pkmn_sets_cache/gen9randombattle.json`
rows minus everything `battle_modifier`'s elimination lists have already ruled
out (`impossible_items`, `impossible_abilities`, `speed_range`,
`rejected_set_signatures`, revealed moves, level, revealed tera), including the
graded evidence-relaxation ladder.

* `sig` = `"<ability>|<item>|<tera_type>|<move,move,move,move sorted>"`.
* `w` = the dataset's raw usage `count` **renormalized over the survivors**.
  This is the **prior restricted to the feasible set**, not a damage-likelihood
  posterior (gap G5).
* `stat_bands` recomputes each surviving set's stats with `fp.helpers.calculate_stats`
  and takes the min/max of hp / atk / spe. `spe` includes the Choice Scarf x1.5,
  matching `PokemonSet.speed_check`. In gen9 randbats most species have a single
  spread, so bands are frequently degenerate `[x, x]`.
* Both are `null` when the candidate list comes back empty.

---

## 4. `field` / `pending` / misc

| field | source |
|---|---|
| `hazards_us` / `hazards_them` | `Battler.side_conditions` -> `{stealthrock, spikes, toxicspikes, stickyweb}` (layer counts) |
| `screens_us` / `screens_them` | `Battler.side_conditions` -> `{reflect, lightscreen, auroraveil, tailwind}` — the value **is** the remaining turn count (`battle_modifier.sidestart` seeds it from `SIDE_CONDITION_DEFAULT_DURATION`, +3 for a Light Clay setter) |
| `weather` / `weather_turns` | `Battle.weather` / `Battle.weather_turns_remaining` (`-1` = permanent/unknown source) |
| `terrain` / `terrain_turns` | `Battle.field` / `Battle.field_turns_remaining` |
| `trick_room_turns` | `Battle.trick_room_turns_remaining` when `Battle.trick_room`, else `null` |
| `gravity` | `Battle.gravity` |
| `pending.wish_us/them` | `Battler.wish` -> `[turns, hp]`, `null` when no wish pending |
| `pending.futuresight_us/them` | `Battler.future_sight[0]`, `null` when none pending |
| `tera_available_us/them` | `not Battler.tera_spent and no party member is terastallized` — the same derivation the engine uses (`poke-engine genx/state.rs:980-987`) |
| `last_actions` | `Battler.last_used_move` for both sides, newest first (gap G8) |
| `game_id` / `turn` / `side` | `Battle.battle_tag` / `Battle.turn` / `Battle.user.name` |

---

## 5. Honest gap list

These are fields the schema asks for that the tracker does **not** carry. Each is
emitted as `null` rather than backed by new tracking.

* **G1 `us[].revealed.item` — `null`.** foul-play tracks what *we* know about the
  opponent's items, never what the opponent knows about ours.
* **G2 `us[].revealed.ability` — `null`.** Same: no record of which of our own
  ability activations were announced on the wire.
* **G3 `us[].revealed.moves` — derived, not tracked.** Emitted as
  `current_pp < max_pp`. PP only ever leaves a move by *using* it (or by Spite,
  which is equally public), so this is a sound derivation rather than invented
  tracking. Caveat: a Leppa Berry / Lunar Dance PP restore can push a used move
  back to full PP and make it read as unrevealed.
  `us[].revealed.tera` is exact — terastallization is always announced.
* **G4 `them[].gender` — `null`.** `Pokemon.from_switch_string` parses species and
  level only; the gender token in the `|switch|` details string is discarded and
  nothing downstream stores it.
* **G5 `them[].candidates[].w` is a restricted prior, not a posterior.** Wiring a
  damage-likelihood posterior means reaching into the search's world sampler; the
  weights here are the dataset usage counts renormalized over the surviving sets.
  The *elimination* evidence (items/abilities/speed/level/moves/tera/rejected
  damage signatures) is fully applied — it is the surviving set, `n`, that carries
  it.
* **G6 `them[].hp_pct` is an estimate.** Showdown reports opponent HP as a rounded
  percentage; `battle_modifier` converts that to an integer HP against the
  species/level max, so the value can sit ~1 HP off the true value.
* **G7 `us[].toxic_count` is side-scoped.** foul-play keeps the Toxic counter in
  `side_conditions` (reset on switch-out, exactly as PS resets
  `statusState.stage`), so it is attributed to the active pokemon and emitted as 0
  for reserves.
* **G8 `last_actions` holds at most 2 entries, not 3.** The tracker keeps exactly
  one `last_used_move` per side; there is no deeper action history to read.
* **G9 `encore_turns` / `taunt_turns` / `slow_start_turns` count turns ELAPSED**,
  as `volatile_status_durations` does throughout `battle_modifier` — not turns
  remaining.
* **G10 `action.slot` / `action.name` can be `null`** if the decision string does
  not resolve to a slot (e.g. a switch target that fell out of the tracked
  reserve). The row is still emitted so the state is not lost; the harvester
  should drop such rows from a policy target.
* **G11 Team-preview decisions are not emitted.** They are none of the three
  request types, and randbats has no team preview.
* **G12 `them` can exceed 6 in the tracker's pathological case.** When live
  tracking builds a second object for one physical opponent pokemon (the
  forme-duplicate condition `fp/battle.py` documents, which raises
  `OverlongPartyError` at the engine boundary), `them` is emitted with whatever
  the tracker holds rather than silently truncated, and
  `them_unrevealed_count` floors at 0. Not observed in the 1.3k-game acceptance
  replay; the harvester should still reject rows with `len(them) > 6`.

## 6. Failure policy

`infostate.emit_row` wraps everything in `try/except`, logs a warning and returns
`None`. A serialization failure can never propagate into the game loop.
