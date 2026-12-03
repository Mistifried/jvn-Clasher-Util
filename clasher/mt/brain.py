# merge tactics brain. numbers are from S11 guides, change later

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .data import BREAKS, TRAIT_WEIGHT, Knowledge, level_mult


@dataclass
class Unit:
    name: str
    star: int = 1
    bar: tuple | None = None   # last seen hp bar centre
    bench: bool = False
    sell: int | None = None


@dataclass
class Offer:
    slot: int
    name: str | None
    cost: int | None
    merges: bool
    traits: tuple = ()


def star_from_price(kn: Knowledge, name, price):
    c = kn.cost(name)
    if not price or not c:
        return 1
    total = price + 1
    for s, mult in ((4, 8), (3, 4), (2, 2), (1, 1)):
        if total >= mult * c * 0.9:
            return s
    return 1


class Brain:
    def __init__(self, kn: Knowledge):
        self.kn = kn
        self.units: list[Unit] = []
        self.targets: list[str] = []

    # --- roster ---
    def copies(self, name):
        return sum(2 ** (u.star - 1) for u in self.units if u.name == name)

    def trait_counts(self, field_only=False):
        c = Counter()
        for n in {u.name for u in self.units if not (field_only and u.bench)}:
            for t in self.kn.traits(n):
                c[t] += 1
        return c

    def choose_targets(self, round_no, offers=()):
        score = Counter()
        for u in self.units:
            for t in self.kn.traits(u.name):
                score[t] += (1.0 + 0.5 * (u.star - 1)) * TRAIT_WEIGHT.get(t, 0.3)
        for o in offers:
            if o.name or o.traits:
                for t in (self.kn.traits(o.name) if o.name else o.traits):
                    score[t] += 0.3 * TRAIT_WEIGHT.get(t, 0.3)
        for t, w in TRAIT_WEIGHT.items():
            score[t] += 0.4 * w  # prior: prefer strong traits when nothing is owned yet
        if self.targets and round_no and round_no >= 4:
            for t in self.targets:  # stickiness, don't flip flop once committed
                score[t] *= 1.35
        self.targets = [t for t, _ in score.most_common(2)]
        return self.targets

    # --- valuation ---
    def unit_value(self, name, star=1, team=None):
        cost = self.kn.cost(name) or 2
        v = (2 ** (star - 1)) * (1.5 + cost * 0.6) * level_mult(name)
        for t in self.kn.traits(name):
            w = TRAIT_WEIGHT.get(t, 0.3)
            v += (5.0 if t in self.targets else 1.0) * w
        # a second copy toward the next merge is worth a lot
        same = [u for u in self.units if u.name == name]
        if len(same) >= 2:
            v += 2.0
        return v

    def offer_value(self, o: Offer, round_no):
        if not o.name:
            # unknown card: go off its trait icon if we know it
            v = (8.0 if o.merges else 1.5) + (o.cost or 2) * 0.3
            for t in o.traits:
                v += (4.5 if t in self.targets else 0.8) * TRAIT_WEIGHT.get(t, 0.3)
            return v
        cost = o.cost or self.kn.cost(o.name)
        v = 0.0
        have = self.copies(o.name)
        if o.merges:
            v += 8.0 + cost
        elif have:
            v += 4.0 + cost * 0.5          # pair toward a merge
        tc = self.trait_counts()
        for t in self.kn.traits(o.name):
            w = TRAIT_WEIGHT.get(t, 0.3)
            if t in self.targets:
                new = not any(u.name == o.name for u in self.units)
                v += 4.5 * w
                if new and (tc[t] + 1) in BREAKS.get(t, ()):
                    v += 3.0 * w          # completes a trait tier
            else:
                v += 0.8 * w
        v += (level_mult(o.name) - 1.0) * 4.0
        # early game: bodies on board matter (hp loss = surviving enemies)
        if round_no and round_no <= 3:
            v += 1.5
        # 4/5 costs that don't fit and aren't merges are meh late
        if cost >= 4 and not have and not any(t in self.targets for t in self.kn.traits(o.name)):
            v -= 2.0
        return v

    def wanted(self, o: Offer) -> bool:
        if o.merges:
            return True
        if o.name and any(u.name == o.name for u in self.units):
            return True
        traits = self.kn.traits(o.name) if o.name else o.traits
        return any(t in self.targets for t in traits)

    def junk(self, bench):
        out = []
        for u in bench:
            if u.name == "?":
                out.append((0.0, u))
                continue
            pair = sum(1 for x in self.units if x.name == u.name) >= 2
            fits = any(t in self.targets for t in self.kn.traits(u.name))
            if not pair and not fits:
                out.append((self.unit_value(u.name, u.star), u))
        return [u for _, u in sorted(out, key=lambda z: z[0])]

    def worst_unit(self, bench_only=False, exclude=None):
        cands = [u for u in self.units if (u.bench or not bench_only) and u is not exclude]
        if not cands:
            return None
        return min(cands, key=lambda u: self.unit_value(u.name, u.star))

    # --- decisions ---
    def pick_buy(self, offers, elixir, bench_free, round_no, team_free):
        # returns (offer, unit to sell first) or None
        self.choose_targets(round_no, offers)
        scored = []
        for o in offers:
            if o.cost is None and o.name:
                o.cost = self.kn.cost(o.name)
            if o.cost is None or o.cost > (elixir or 0):
                continue
            scored.append((self.offer_value(o, round_no), o))
        if not scored:
            return None
        scored.sort(key=lambda z: -z[0])
        v, o = scored[0]
        threshold = 3.0
        if v < threshold:
            return None
        if o.merges or bench_free > 0 or team_free > 0:
            return o, None
        # bench full: only make room for something clearly better
        w = self.worst_unit(bench_only=True)
        if w and v > self.unit_value(w.name, w.star) + 2.0:
            return o, w
        return None

    def pick_cycle(self, offers, elixir, bench_free, reserve=2):
        # spear goblin is basically a free cycle
        if bench_free <= 0 or elixir is None:
            return None
        cands = [o for o in offers if o.cost is not None and o.cost <= elixir - reserve and not o.merges]
        if not cands:
            return None
        sg = [o for o in cands if o.name == "Spear Goblin"]
        return sg[0] if sg else min(cands, key=lambda o: o.cost)

    def field_plan(self, team_size):
        ranked = sorted(self.units, key=lambda u: -self.unit_value(u.name, u.star))
        return ranked[:team_size]

    def on_bought(self, name):
        self.units.append(Unit(name=name, star=1, bench=True))
        self._merge()

    def _merge(self):
        changed = True
        while changed:
            changed = False
            seen = {}
            for u in self.units:
                k = (u.name, u.star)
                if k in seen and u.star < 4:
                    a = seen[k]
                    keep, drop = (a, u) if not a.bench else (u, a)
                    keep.star += 1
                    self.units.remove(drop)
                    changed = True
                    break
                seen[k] = u

    def summary(self):
        tc = self.trait_counts(field_only=True)
        us = ", ".join(f"{u.name}{'*' * u.star}{'(b)' if u.bench else ''}" for u in self.units)
        return f"targets={self.targets} traits={dict(tc)} units=[{us}]"
