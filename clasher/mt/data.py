# merge tactics troops + traits (S11). tapping units in game overrides this via data/mt/learned.json

from __future__ import annotations

import json
from pathlib import Path

LEARNED = Path(__file__).resolve().parents[2] / "data" / "mt" / "learned.json"

# name: (cost, traits, range). range 1 = melee
TROOPS: dict[str, tuple[int, tuple[str, ...], int]] = {
    "Skeletons": (0, ("Undead",), 1),
    "Archers": (2, ("Clan",), 4),
    "Barbarians": (2, ("Clan",), 1),
    "Wizard": (2, ("Clan", "Blaster"), 3),
    "Knight": (2, ("Noble",), 1),
    "Princess": (2, ("Noble",), 5),
    "Dart Goblin": (2, ("Goblin",), 4),
    "Goblins": (2, ("Goblin",), 1),
    "Spear Goblin": (2, ("Goblin",), 3),
    "Bomber": (2, ("Undead",), 3),
    "Royal Ghost": (2, ("Undead",), 1),
    "Firecracker": (2, ("Forest",), 4),
    "Magic Archer": (2, ("Forest",), 4),
    "Giant": (3, ("Clan",), 1),
    "Valkyrie": (3, ("Clan",), 1),
    "Musketeer": (3, ("Noble",), 3),
    "Royal Giant": (3, ("Noble",), 3),
    "Goblin Cage": (3, ("Goblin",), 1),
    "Goblin Demolisher": (3, ("Goblin",), 2),
    "Giant Skeleton": (3, ("Undead",), 1),
    "Witch": (3, ("Undead",), 4),
    "Baby Dragon": (3, ("Forest",), 3),
    "Bandit": (3, ("Forest",), 1),
    "Prince": (3, ("Rider",), 1),
    "Electro Giant": (3, ("Giant", "Superstar"), 1),
    "Executioner": (3, ("Ace", "Blaster"), 3),
    "Mini P.E.K.K.A": (3, ("Boss",), 1),
    "Archer Queen": (4, ("Clan",), 4),
    "Golden Knight": (4, ("Noble",), 1),
    "Goblin Machine": (4, ("Goblin",), 1),
    "Skeleton Dragons": (4, ("Undead",), 3),
    "Skeleton King": (4, ("Undead",), 1),
    "Boss Bandit": (4, ("Forest",), 1),
    "Electro Wizard": (4, ("Electric", "Mage"), 3),
    "P.E.K.K.A": (4, ("Boss",), 1),
    "Mega Knight": (4, ("Boss",), 1),
    "Dark Prince": (5, ("Rider",), 1),
    "Hog Rider": (5, ("Rider",), 1),
    "Ram Rider": (5, ("Rider",), 1),
    "Monk": (5, ("Boss",), 1),
}

# trait breakpoints (units per tier)
BREAKS: dict[str, tuple[int, ...]] = {
    "Clan": (2, 4, 6), "Noble": (2, 4, 6), "Goblin": (2, 4, 6), "Undead": (2, 4, 6),
    "Forest": (2, 4, 6), "Rider": (1, 2, 3, 4), "Boss": (1, 2, 3, 4), "Blaster": (2, 4),
    "Giant": (2,), "Superstar": (2, 4), "Ace": (2, 4), "Electric": (1, 2), "Mage": (2,),
}

# trait tier values from S11, update for S12
TRAIT_WEIGHT: dict[str, float] = {
    "Clan": 1.0, "Noble": 1.0, "Undead": 0.85, "Forest": 0.9, "Rider": 0.6, "Boss": 0.8,
    "Goblin": 0.55, "Blaster": 0.6, "Ace": 0.6, "Giant": 0.3, "Superstar": 0.3,
    "Electric": 0.4, "Mage": 0.3,
}

# my card levels (11/30). unknowns default to 12
LEVELS: dict[str, int] = {
    "Knight": 15, "Archers": 15, "Spear Goblin": 14, "Bomber": 12, "Barbarians": 13,
    "Dart Goblin": 12, "Princess": 10, "Firecracker": 15, "Royal Ghost": 10, "Magic Archer": 10,
    "Giant": 15, "Musketeer": 12, "Goblin Cage": 10, "Valkyrie": 11, "Witch": 12,
    "Baby Dragon": 10, "Royal Giant": 16, "Giant Skeleton": 12, "Goblin Demolisher": 11,
    "Bandit": 10, "Goblin Machine": 10, "Skeleton King": 12, "Golden Knight": 12,
    "Archer Queen": 12, "Boss Bandit": 11, "Mega Knight": 11, "Hog Rider": 15, "Dark Prince": 10,
    "Prince": 12,
}
# plan: noble (royal giant 16, knight 15) + clan (archers 15, giant 15, barbs 13)
TRAIT_WEIGHT["Noble"] = 1.15
TRAIT_WEIGHT["Clan"] = 1.05


def level_mult(name: str) -> float:
    return 1.08 ** (LEVELS.get(name, 12) - 12)


# copies of each troop in the shared pool by cost (S11)
POOL_COPIES = {0: 99, 2: 8, 3: 6, 4: 4, 5: 4}


# ocr sometimes spits out cyrillic/greek look-alike letters, so normalize those
_HOMO = str.maketrans("аеорсухкмтнвіїјѕԁɡαεοτνκρχ", "aeopcyxkmthbiijsdgaeotvkpx")


def norm(name: str) -> str:
    return "".join(c for c in name.lower().translate(_HOMO) if c.isalnum() and c.isascii())


class Knowledge:
    def __init__(self):
        self.troops = {k: (c, tuple(t), r) for k, (c, t, r) in TROOPS.items()}
        self.by_norm = {norm(k): k for k in self.troops}
        self.learned = {}
        if LEARNED.exists():
            self.learned = json.loads(LEARNED.read_text())
            for name, d in self.learned.items():
                old = self.troops.get(name, (d.get("cost", 3), (), 1))
                cost = d.get("cost", old[0])
                traits = tuple(d.get("traits") or old[1])
                rng = d.get("range", old[2])
                self.troops[name] = (cost, traits, rng)
                self.by_norm[norm(name)] = name

    def norm_exact(self, text: str) -> str | None:
        return self.by_norm.get(norm(text))

    def canon(self, text: str) -> str | None:
        n = norm(text)
        if not n:
            return None
        if n in self.by_norm:
            return self.by_norm[n]
        for k, v in self.by_norm.items():  # plurals / truncation: "spear goblins", "mini pekka"
            if len(n) >= 4 and (k.startswith(n) or n.startswith(k)):
                return v
        import difflib
        m = difflib.get_close_matches(n, list(self.by_norm), n=1, cutoff=0.8)
        return self.by_norm[m[0]] if m else None

    def learn(self, name: str, cost=None, traits=None, rng=None):
        d = self.learned.setdefault(name, {})
        if cost is not None:
            d["cost"] = cost
        if traits:
            d["traits"] = list(traits)
        if rng is not None:
            d["range"] = rng
        old = self.troops.get(name, (cost or 3, (), 1))
        self.troops[name] = (cost if cost is not None else old[0], tuple(traits or old[1]),
                             rng if rng is not None else old[2])
        self.by_norm[norm(name)] = name
        LEARNED.parent.mkdir(parents=True, exist_ok=True)
        LEARNED.write_text(json.dumps(self.learned, indent=1, sort_keys=True))

    def cost(self, name):
        return self.troops.get(name, (3,))[0]

    def traits(self, name):
        return self.troops.get(name, (0, ()))[1]

    def melee(self, name):
        return self.troops.get(name, (0, (), 1))[2] <= 1

    def trait_names(self):
        names = set(BREAKS)
        for _, t, _ in self.troops.values():
            names.update(t)
        return names
