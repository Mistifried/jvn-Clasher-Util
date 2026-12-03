# the comp we run every game (S12): golden knight + 4 ace
# gk, mega knight, pekka, dark prince, mini pekka, knight + bandit 7th
#
# shop order: perm merge > spear goblins > temp merge > missing trait troop > refresh > save
# never sell a perm troop, fill the field before combat

from __future__ import annotations

# perm troops + how bad we want them (golden knight on top)
PERMANENT = {
    "Golden Knight": 10, "Mega Knight": 8, "P.E.K.K.A": 8, "Dark Prince": 6, "Mini P.E.K.K.A": 6, "Knight": 4,
}
SEVENTH = "Bandit"
ECONOMY = ("Spear Goblin", "Goblins", "Goblin")
EARLY_GOOD = ("Knight", "Goblins", "Goblin", "Spear Goblin", "Firecracker")

# deploy hexes, measured off hp bars (bars sit ~0.04 above the hex centre)
# row 0 = front, rows 0/2 and 1/3 are offset half a hex
_R02_X = (0.29, 0.42, 0.545, 0.67)
_R13_X = (0.22, 0.35, 0.48, 0.61, 0.74)
ROW_DROP_Y = (0.592, 0.632, 0.675, 0.717)
HEXES = [[(x, ROW_DROP_Y[r]) for x in (_R02_X if r % 2 == 0 else _R13_X)] for r in range(4)]
COL_X = _R13_X
ROW_Y = ROW_DROP_Y

# my formation
FORMATION = {
    "Mega Knight": HEXES[0][1], "Knight": HEXES[0][3],                       # front: tanks
    "Dark Prince": HEXES[1][0], "Golden Knight": HEXES[1][2], "P.E.K.K.A": HEXES[1][3],
    "Mini P.E.K.K.A": HEXES[3][0],                                          # back-left corner
    "Bandit": HEXES[3][4],
}
FILLER_MELEE = [HEXES[0][2], HEXES[0][0], HEXES[1][1], HEXES[1][4], HEXES[2][1], HEXES[2][2]]
FILLER_RANGED = [HEXES[3][2], HEXES[3][1], HEXES[3][3], HEXES[2][1], HEXES[2][2], HEXES[2][0]]
ALL_HEXES = [h for row in (HEXES[1], HEXES[2], HEXES[0], HEXES[3]) for h in row]


def spot(col_row):
    a, b = col_row
    if isinstance(a, float):          # already a screen point (FORMATION)
        return a, b
    return COL_X[a], ROW_Y[b]


def is_perm(name, team_size=6):
    if name in PERMANENT:
        return True
    return name == SEVENTH and team_size >= 7


def keep_value(name, star, team_size=6):
    # 2* temp ~= 1* knight, any 1* perm carry beats a 2* temp
    perm = is_perm(name, team_size)
    v = (2 ** (star - 1)) * (2.2 if perm else 1.0)       # any comp troop beats a 2-star temp
    if perm:
        v += PERMANENT.get(name, 3) / 10
    if name == "Golden Knight":
        v += 3.0                       # the carry always plays (1* GK 6.2 > 2* Mega Knight 5.2)
    if name == "?":
        v = 0.9 * (2 ** (star - 1))
    return v


# quest / orb reward picks, best first (my list)
REWARD_RULES = [
    (lambda t: "copy" in t and any(n.lower() in t for n in PERMANENT),
     97, "copy of a comp troop (any star)"),
    (lambda t: "merge" in t and ("elixir" in t or "+1" in t), 100, "next merges give +1 elixir"),
    (lambda t: "team" in t and ("size" in t or "capacity" in t or "+1" in t), 95, "extra team capacity"),
    (lambda t: "elixir" in t and "round" in t, 80, "+1 elixir per round"),
    (lambda t: ("3-star" in t or "3 star" in t or "three" in t), 78, "free 3-star troop"),
    (lambda t: ("2-star" in t or "2 star" in t or "two" in t), 75, "free 2-star troop"),
    (lambda t: "dagger" in t, 72, "Duchess' Dagger"),
    (lambda t: "income" in t, 80, "Steady Income (+1 elixir/round)"),
    (lambda t: "recruit" in t or "locked troop" in t or "random 1-star" in t, 65, "New Recruit (mystery troop, sell it)"),
    (lambda t: "elixir" in t, 60, "instant elixir"),
    (lambda t: "emblem" in t and "ace" in t, 50, "Ace Emblem (our comp is Ace)"),
    (lambda t: "trait" in t, 35, "trait equipment"),
    (lambda t: "equipment" in t, 30, "random equipment"),
]


def reward_score(text: str):
    t = text.lower()
    if "copy" in t:
        # copy of a comp troop: more stars first, then the one we want most (gk)
        names = [n for n in PERMANENT if n.lower() in t]
        if names:
            n = max(names, key=len)                    # "golden knight" over "knight"
            star = 3 if ("3-star" in t or "3 star" in t) else 2 if ("2-star" in t or "2 star" in t) else 1
            return 90 + 2 * star + PERMANENT[n] / 10, f"{star}-star {n} copy"
    for f, s, label in REWARD_RULES:
        if f(t):
            return s, label
    return 0, ""
