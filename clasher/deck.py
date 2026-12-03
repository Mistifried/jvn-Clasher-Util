# deck + card data. evo/hero stuff is off till they unlock (EVO_HERO_ENABLED)

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

EVO_HERO_ENABLED = False


class Role(Enum):
    WIN_CON = "win_con"
    TANK = "tank"
    AIR_DEF = "air_def"
    BUILDING = "building"
    SPELL = "spell"
    CYCLE = "cycle"
    SWARM = "swarm"
    SUPPORT = "support"


@dataclass(frozen=True)
class Card:
    name: str
    cost: int
    roles: tuple[Role, ...]
    targets_air: bool = False
    targets: str = "ground"  # "ground" | "air_ground" | "buildings" | "spell"
    splash: bool = False
    # evo: plays needed before the next one comes out evolved
    evo_cycles: int | None = None
    # hero: ability cost (None = no hero)
    hero_ability_cost: int | None = None


# hog 2.6. evo/hero numbers are a guess, check when they unlock
HOG_26 = [
    Card("hog_rider", 4, (Role.WIN_CON,), targets="buildings"),
    Card("musketeer", 4, (Role.AIR_DEF, Role.SUPPORT), targets_air=True, targets="air_ground",
         evo_cycles=2, hero_ability_cost=1),
    Card("cannon", 3, (Role.BUILDING,), evo_cycles=2),
    Card("ice_golem", 2, (Role.TANK, Role.CYCLE), targets="buildings", hero_ability_cost=1),
    Card("fireball", 4, (Role.SPELL,), targets="spell", splash=True),
    Card("the_log", 2, (Role.SPELL,), targets="spell", splash=True),
    Card("ice_spirit", 1, (Role.CYCLE,), targets_air=True, targets="air_ground", splash=True, evo_cycles=2),
    Card("skeletons", 1, (Role.CYCLE, Role.SWARM), evo_cycles=2),
]
# x-bow 3.0, my deck (lvl 15-16). tesla + knight evo, ice wiz hero
XBOW = [
    Card("x_bow", 6, (Role.WIN_CON, Role.BUILDING), targets="ground"),
    Card("tesla", 4, (Role.BUILDING, Role.AIR_DEF), targets_air=True, targets="air_ground"),
    Card("knight", 3, (Role.TANK,)),
    Card("ice_wizard", 3, (Role.SUPPORT, Role.AIR_DEF), targets_air=True, targets="air_ground", splash=True),
    Card("little_prince", 3, (Role.SUPPORT, Role.AIR_DEF), targets_air=True, targets="air_ground"),
    Card("skeletons", 1, (Role.CYCLE, Role.SWARM)),
    Card("fireball", 4, (Role.SPELL,), targets="spell", splash=True),
    Card("the_log", 2, (Role.SPELL,), targets="spell", splash=True),
]
DECKS = {"hog26": HOG_26, "xbow": XBOW}
CARDS = {c.name: c for c in HOG_26}


def use_deck(name: str) -> None:
    # updates CARDS in place so every import sees it
    CARDS.clear()
    CARDS.update({c.name: c for c in DECKS[name]})

# which card's in each special slot. only matters if EVO_HERO_ENABLED
MY_SLOTS = {
    "evo": "skeletons",      # purple slot
    "hero": "musketeer",     # gold slot
    "wild": "cannon",        # purple/gold slot, used as an evo here
}
WILD_IS_EVO = True


@dataclass
class EvoHeroState:
    evo_cards: dict[str, int] = field(default_factory=dict)   # card -> plays needed
    hero_cards: dict[str, int] = field(default_factory=dict)  # card -> ability cost
    plays: dict[str, int] = field(default_factory=dict)       # card -> plays since last evo
    hero_on_field: set[str] = field(default_factory=set)
    hero_ability_used: set[str] = field(default_factory=set)
    enabled: bool = EVO_HERO_ENABLED

    @classmethod
    def mine(cls) -> "EvoHeroState":
        st = cls()
        if not st.enabled:
            return st
        evo_names = [MY_SLOTS["evo"]] + ([MY_SLOTS["wild"]] if WILD_IS_EVO else [])
        hero_names = [MY_SLOTS["hero"]] + ([] if WILD_IS_EVO else [MY_SLOTS["wild"]])
        for n in evo_names:
            if CARDS[n].evo_cycles:
                st.evo_cards[n] = CARDS[n].evo_cycles
        for n in hero_names:
            if CARDS[n].hero_ability_cost is not None:
                st.hero_cards[n] = CARDS[n].hero_ability_cost
        return st

    # --- evos ---
    def is_evo_ready(self, card: str) -> bool:
        if not self.enabled or card not in self.evo_cards:
            return False
        return self.plays.get(card, 0) >= self.evo_cards[card]

    def on_play(self, card: str) -> bool:
        if not self.enabled:
            return False
        evolved = self.is_evo_ready(card)
        if card in self.evo_cards:
            self.plays[card] = 0 if evolved else self.plays.get(card, 0) + 1
        if card in self.hero_cards:
            self.hero_on_field.add(card)
            self.hero_ability_used.discard(card)
        return evolved

    # --- heroes ---
    def on_unit_died(self, card: str) -> None:
        self.hero_on_field.discard(card)

    def can_use_ability(self, card: str, elixir: float) -> bool:
        return (
            self.enabled
            and card in self.hero_on_field
            and card not in self.hero_ability_used
            and elixir >= self.hero_cards[card]
        )

    def on_ability_used(self, card: str) -> None:
        self.hero_ability_used.add(card)


def should_use_hero_ability(card: str, *, threat_value: float, hero_hp_frac: float) -> bool:
    # placeholder, come back to this once heroes unlock
    if not EVO_HERO_ENABLED:
        return False
    return threat_value >= 4 or hero_hp_frac < 0.25
