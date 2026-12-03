# world model: unit tracks, their plays, elixir + cycle

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .detector import Det
from .units import GROUP_CARDS, info

REGEN = {"single": 1 / 2.8, "double": 1 / 1.4, "triple": 1 / 0.933}

# units that spawn other units: spawner -> what it makes
SPAWNERS = {
    "night-witch": {"bat", "bat-evolution"},
    "witch": {"skeleton"},
    "tombstone": {"skeleton"},
    "graveyard": {"skeleton"},
    "goblin-hut": {"spear-goblin"},
    "barbarian-hut": {"barbarian"},
    "furnace": {"fire-spirit"},
    "lava-hound": {"lava-pup"},
    "golem": {"golemite"},
    "elixir-golem-big": {"elixir-golem-mid", "elixir-golem-small"},
    "giant-skeleton": {"bomb"},
    "goblin-cage": {"goblin-brawler"},
    "phoenix-big": {"phoenix-egg", "phoenix-small"},
    "skeleton-barrel": {"skeleton"},
    "goblin-drill": {"goblin"},
    "goblin-barrel": {"goblin"},
    "skeleton-king": {"skeleton"},
}


@dataclass
class Track:
    id: int
    name: str
    enemy: bool
    tx: float
    ty: float
    first_t: float
    last_t: float
    hits: int = 1
    vy: float = 0.0          # tiles / s (positive = moving toward our side)
    vx: float = 0.0
    counted: bool = False    # already turned into a card play
    votes: dict = field(default_factory=dict)  # class -> summed confidence (labels flicker)
    conf_sum: float = 0.0
    hp: float = 1.0          # hp left (bars only go down, keep the low read)
    answered: int = 0        # how many of our cards were spent on it
    last_answer_t: float = -99.0
    first_ty: float = 0.0    # where it was first seen (late play counting)

    @property
    def u(self):
        return info(self.name)

    @property
    def lane(self) -> str:
        return "left" if self.tx < 9 else "right"

    def age(self, now: float) -> float:
        return now - self.first_t

    def at(self, lead: float) -> tuple[float, float]:
        vx = max(-3.0, min(3.0, self.vx))
        vy = max(-3.0, min(4.0, self.vy))
        return self.tx + vx * lead, self.ty + vy * lead

    @property
    def value(self) -> float:
        u = self.u
        base = u.cost / GROUP_CARDS.get(u.card, 1) if u.kind != "spawn" else 0.5
        return base * self.hp  # a half-dead unit is worth half


@dataclass
class CardPlay:
    t: float
    card: str
    cost: int
    tx: float
    ty: float


@dataclass
class World:
    tracks: dict[int, Track] = field(default_factory=dict)
    next_id: int = 1
    opp_elixir: float | None = None
    opp_leaked: float = 0.0
    opp_plays: list[CardPlay] = field(default_factory=list)
    opp_deck: list[str] = field(default_factory=list)
    my_plays: list[tuple[float, str]] = field(default_factory=list)
    my_play_spots: list = field(default_factory=list)   # (t, card, tile) of our recent plays
    deck_hint: list[str] = field(default_factory=list)   # their deck from previous matches
    last_t: float | None = None

    # --- update ---
    def update(self, dets: list[Det], now: float, phase: str, my_elixir: float) -> list[CardPlay]:
        if self.opp_elixir is None:
            self.opp_elixir = my_elixir  # both players start equal
        dt = 0.0 if self.last_t is None else max(0.0, now - self.last_t)
        self.last_t = now
        gain = REGEN[phase] * dt
        if self.opp_elixir + gain > 10:
            self.opp_leaked += self.opp_elixir + gain - 10
        self.opp_elixir = min(10.0, self.opp_elixir + gain)

        # match detections to tracks by position, name = confidence weighted vote
        used = set()
        for d in sorted(dets, key=lambda d: -d.conf):
            best, bd = None, None
            for tr in self.tracks.values():
                if tr.id in used or tr.enemy != d.enemy or now - tr.last_t > 2.0:
                    continue
                dist = math.hypot(tr.tx - d.tx, tr.ty - d.ty)
                limit = 2.5 if tr.name == d.name else 1.2
                if info(tr.name).air != d.u.air:
                    limit = min(limit, 0.8)
                score = dist - (0.6 if tr.name == d.name else 0.0)
                if dist < limit and (bd is None or score < bd):
                    best, bd = tr, score
            if best:
                gap = max(now - best.last_t, 1e-3)
                if gap < 1.0:
                    best.vy = 0.6 * best.vy + 0.4 * (d.ty - best.ty) / gap
                    best.vx = 0.6 * best.vx + 0.4 * (d.tx - best.tx) / gap
                best.tx, best.ty, best.last_t = d.tx, d.ty, now
                best.hits += 1
                best.conf_sum += d.conf
                if d.hp < best.hp:
                    best.hp = d.hp
                best.votes[d.name] = best.votes.get(d.name, 0.0) + d.conf
                best.name = max(best.votes, key=best.votes.get)
                used.add(best.id)
            else:
                tr = Track(self.next_id, d.name, d.enemy, d.tx, d.ty, now, now,
                           votes={d.name: d.conf}, conf_sum=d.conf, hp=d.hp)
                tr.first_ty = d.ty
                # enemy ground troop popping up deep behind our towers = our own unit mislabeled
                tr.phantom = d.enemy and not d.u.air and d.ty > 27 and d.u.kind == "troop"
                if d.enemy and not tr.phantom:
                    # our fresh unit read as enemy (evo/hero skins), shows up right where we played
                    near_mine = any(now - pt <= 3.5 and tile is not None and
                                    math.hypot(tile[0] - d.tx, tile[1] - d.ty) <= 4.0
                                    for pt, _c, tile in self.my_play_spots)
                    tr.phantom = near_mine or (d.u.kind == "building" and d.ty >= 16.5)
                self.tracks[tr.id] = tr
                used.add(tr.id)
                self.next_id += 1
        # drop tracks not seen for a while
        for k in [k for k, t in self.tracks.items() if now - t.last_t > 2.5]:
            del self.tracks[k]
        return self._infer_plays(now)

    def _infer_plays(self, now: float) -> list[CardPlay]:
        # 3 solid hits within 4s, or a weak-at-first 3+ elixir unit once it's solid,
        # otherwise their elixir estimate drifts to 10
        new = [t for t in self.tracks.values() if t.enemy and not t.counted and t.hits >= 3
               and t.conf_sum / t.hits >= 0.6 and not getattr(t, "phantom", False)
               and (now - t.first_t < 4.0 or (now - t.first_t < 15.0 and t.hits >= 6
                                              and t.u.cost >= 3 and t.first_ty <= 12.0))]
        plays = []
        for t in new:
            u = t.u
            t.counted = True
            if u.kind in ("spawn", "ui") or u.cost == 0:
                continue
            # spawned by an enemy spawner nearby (night witch bats, huts...) -> not a play
            if any(s.enemy and s.id != t.id and s.name in SPAWNERS and t.name in SPAWNERS[s.name]
                   and math.hypot(s.tx - t.tx, s.ty - t.ty) < 5 for s in self.tracks.values()):
                continue
            # cycle rule: anything in their last 4 is a re-detect (mirror aside)
            if u.card in self.opp_recent_cards(4) and "mirror" not in self.opp_deck:
                continue
            # same card counted nearby recently -> same group or a re-detect
            dup = any(p.card == u.card and now - p.t < 5.0 and math.hypot(p.tx - t.tx, p.ty - t.ty) < 6 for p in self.opp_plays[-8:])
            if dup:
                continue
            # popping up deep mid walk = re-detect, unless it's a spell/drop
            if u.kind == "spell" and t.conf_sum / t.hits < 0.75:
                continue  # spells misdetect more often; only count confident ones
            lands_anywhere = u.kind == "spell" or u.card in ("miner", "goblin-barrel", "graveyard", "goblin-drill")
            if not lands_anywhere and min(t.ty, t.first_ty if now - t.first_t >= 4.0 else t.ty) > 17.5:
                continue
            p = CardPlay(now, u.card, u.cost, t.tx, t.ty)
            self.opp_plays.append(p)
            plays.append(p)
            self.opp_elixir = max(0.0, self.opp_elixir - u.cost)
            if u.card not in self.opp_deck:
                self.opp_deck.append(u.card)
        return plays

    def note_my_play(self, now: float, card: str, tile=None) -> None:
        self.my_plays.append((now, card))
        self.my_play_spots.append((now, card, tile))
        self.my_play_spots = [p for p in self.my_play_spots if now - p[0] < 6.0]

    # --- queries ---
    def enemies(self, now: float, max_age: float = 0.6) -> list[Track]:
        known = self.known_cards()
        deck_full = len(known) >= 8
        out = []
        for t in self.tracks.values():
            if not t.enemy or now - t.last_t > max_age or t.u.kind == "ui" or t.hits < 2:
                continue
            if getattr(t, "phantom", False):
                continue
            # outside their known 8: only count a really solid detection
            if deck_full and t.u.kind != "spawn" and t.u.card not in known and \
                    not (t.hits >= 4 and t.conf_sum / t.hits >= 0.75):
                continue
            out.append(t)
        return out

    def mine(self, now: float, max_age: float = 0.6) -> list[Track]:
        return [t for t in self.tracks.values() if not t.enemy and now - t.last_t <= max_age]

    def opp_recent_cards(self, n: int = 4) -> list[str]:
        return [p.card for p in self.opp_plays[-n:]]

    def opp_possible_hand(self) -> list[str] | None:
        if len(self.opp_deck) < 8:
            return None
        recent = set(self.opp_recent_cards(4))
        return [c for c in self.opp_deck if c not in recent]

    def opp_hand_known(self) -> list[str] | None:
        deck = self.known_cards()
        if len(deck) < 8:
            return None
        queue = set(self.opp_recent_cards(4))
        return [c for c in deck if c not in queue]

    def opp_next_card(self) -> str | None:
        last4 = self.opp_recent_cards(4)
        return last4[0] if len(last4) == 4 else None

    def plays_until_back(self, card: str) -> int:
        # 0 = in hand / unknown
        last4 = self.opp_recent_cards(4)
        if card not in last4:
            return 0
        return last4.index(card) + 1

    def my_plays_until(self, card: str) -> int:
        last4 = [c for _, c in self.my_plays[-4:]]
        if card not in last4:
            return 0
        return last4.index(card) + 1

    def opp_card_available(self, card: str) -> bool:
        return card not in self.opp_recent_cards(4)

    def known_cards(self) -> list[str]:
        # max 8, this match wins
        out = list(dict.fromkeys(self.opp_deck + self.deck_hint))
        return out[:8] if len(self.opp_deck) <= 8 else out

    def opp_has_seen(self, *cards: str) -> bool:
        return any(c in self.known_cards() for c in cards)

    def summary(self) -> str:
        hand = self.opp_hand_known()
        return (f"opp_elixir~{self.opp_elixir:.1f} leaked={self.opp_leaked:.1f} "
                f"deck={self.opp_deck} last4={self.opp_recent_cards(4)} "
                f"hand={hand if hand else '?'} next={self.opp_next_card()}")
