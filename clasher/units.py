# every unit the detector knows: card, cost, targets, category
# spawn=True stuff never counts as a play

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Unit:
    card: str            # card this unit belongs to
    cost: int            # elixir cost of that card (0 for non-cards)
    air: bool = False
    targets: str = "ground"   # "ground" | "any" | "buildings" | "none"
    splash: bool = False
    kind: str = "troop"       # troop | building | spell | spawn | ui
    cat: str = "support"      # defensive category, see CATEGORIES
    hp: str = "mid"           # low | mid | high  (for "worth defending" and value math)


# defensive categories -> how we answer (see playbook.Hog26.defend):
# bt_tank     building-targeting ground tank (Giant, Golem, RG, E-Giant...): Cannon 4-3 + Musketeer
# bt_fast     fast building-targeter (Hog, Ram, Royal Hogs, Battle Ram, Wall Breaker): Cannon 4-2 + 1-cost
# bt_air      building-targeting air (Balloon, Lava Hound): Musketeer + Cannon pull + Ice Spirit; never ground cards
# melee_tank  big single-target melee (PEKKA, Mini P, Prince, Knight, Lumberjack...): Skeletons/Ice Golem kite + Cannon
# splash_melee splash melee (Valk, MK, Dark Prince, Bowler, Exe, GK...): Cannon + Musketeer at range, Ice Golem tank, no skeletons
# ranged      ranged support (Musketeer, Wizard, Witch, E-Wiz, Archers, Princess...): Fireball/Log for value, else tower
# swarm_g     ground swarm (Skeleton Army, Goblins, Barbarians, Guards...): Log
# swarm_a     air swarm (Bats, Minions, Horde, Skelly Dragons...): Ice Spirit / Musketeer / Fireball
# air_single  single air (Baby D, Inferno D, Mega Minion, E-Dragon, Phoenix, Flying Machine): Musketeer + Ice Spirit
# siege       X-Bow / Mortar: Hog it / Ice Golem tank, defend with Cannon pull
# building    other buildings: ignore defensively (Hog/Fireball later)
# minor       spirits, tiny stuff: let the tower handle it
# spell       spells: track elixir only
CATEGORIES = (
    "bt_tank", "bt_fast", "bt_air", "melee_tank", "splash_melee", "ranged",
    "swarm_g", "swarm_a", "air_single", "siege", "building", "minor", "spell", "ui",
)

U = Unit
UNITS: dict[str, Unit] = {
    # --- towers / UI (never threats) ---
    "king-tower": U("tower", 0, kind="ui", cat="ui"),
    "queen-tower": U("tower", 0, kind="ui", cat="ui"),
    "cannoneer-tower": U("tower", 0, kind="ui", cat="ui"),
    "dagger-duchess-tower": U("tower", 0, kind="ui", cat="ui"),
    "dagger-duchess-tower-bar": U("ui", 0, kind="ui", cat="ui"),
    "tower-bar": U("ui", 0, kind="ui", cat="ui"),
    "king-tower-bar": U("ui", 0, kind="ui", cat="ui"),
    "bar": U("ui", 0, kind="ui", cat="ui"),
    "bar-level": U("ui", 0, kind="ui", cat="ui"),
    "clock": U("ui", 0, kind="ui", cat="ui"),
    "emote": U("ui", 0, kind="ui", cat="ui"),
    "text": U("ui", 0, kind="ui", cat="ui"),
    "elixir": U("ui", 0, kind="ui", cat="ui"),
    "selected": U("ui", 0, kind="ui", cat="ui"),
    "skeleton-king-bar": U("ui", 0, kind="ui", cat="ui"),
    "evolution-symbol": U("ui", 0, kind="ui", cat="ui"),
    "ice-spirit-evolution-symbol": U("ui", 0, kind="ui", cat="ui"),
    "skeleton-king-skill": U("ui", 0, kind="ui", cat="ui"),
    "dirt": U("ui", 0, kind="ui", cat="ui"),
    # --- 1-2 elixir ---
    "skeleton": U("skeletons", 1, targets="ground", cat="swarm_g", hp="low"),
    "skeleton-evolution": U("skeletons", 1, targets="ground", cat="swarm_g", hp="low"),
    "electro-spirit": U("electro-spirit", 1, targets="any", cat="minor", hp="low"),
    "fire-spirit": U("fire-spirit", 1, targets="any", splash=True, cat="minor", hp="low"),
    "ice-spirit": U("ice-spirit", 1, targets="any", splash=True, cat="minor", hp="low"),
    "ice-spirit-evolution": U("ice-spirit", 1, targets="any", splash=True, cat="minor", hp="low"),
    "heal-spirit": U("heal-spirit", 1, targets="any", cat="minor", hp="low"),
    "goblin": U("goblins", 2, targets="ground", cat="swarm_g", hp="low"),
    "spear-goblin": U("spear-goblins", 2, targets="any", cat="swarm_g", hp="low"),
    "bomber": U("bomber", 2, targets="ground", splash=True, cat="ranged", hp="low"),
    "bomber-evolution": U("bomber", 2, targets="ground", splash=True, cat="ranged", hp="low"),
    "bat": U("bats", 2, air=True, targets="any", cat="swarm_a", hp="low"),
    "bat-evolution": U("bats", 2, air=True, targets="any", cat="swarm_a", hp="low"),
    "zap": U("zap", 2, kind="spell", cat="spell"),
    "zap-evolution": U("zap", 2, kind="spell", cat="spell"),
    "giant-snowball": U("giant-snowball", 2, kind="spell", cat="spell"),
    "ice-golem": U("ice-golem", 2, targets="buildings", cat="bt_tank", hp="mid"),
    "barbarian-barrel": U("barbarian-barrel", 2, kind="spell", cat="spell"),
    "barbarian": U("barbarians", 5, targets="ground", cat="swarm_g", hp="mid"),
    "barbarian-evolution": U("barbarians", 5, targets="ground", cat="swarm_g", hp="mid"),
    "wall-breaker": U("wall-breakers", 2, targets="buildings", splash=True, cat="bt_fast", hp="low"),
    "wall-breaker-evolution": U("wall-breakers", 2, targets="buildings", splash=True, cat="bt_fast", hp="low"),
    "rage": U("rage", 2, kind="spell", cat="spell"),
    "the-log": U("the-log", 2, kind="spell", cat="spell"),
    "mirror": U("mirror", 1, kind="spell", cat="spell"),
    # --- 3 elixir ---
    "archer": U("archers", 3, targets="any", cat="ranged", hp="low"),
    "archer-evolution": U("archers", 3, targets="any", cat="ranged", hp="low"),
    "arrows": U("arrows", 3, kind="spell", cat="spell"),
    "knight": U("knight", 3, targets="ground", cat="melee_tank", hp="high"),
    "knight-evolution": U("knight", 3, targets="ground", cat="melee_tank", hp="high"),
    "minion": U("minions", 3, air=True, targets="any", cat="swarm_a", hp="low"),
    "cannon": U("cannon", 3, kind="building", targets="ground", cat="building"),
    "skeleton-barrel": U("skeleton-barrel", 3, air=True, targets="buildings", cat="bt_air", hp="low"),
    "firecracker": U("firecracker", 3, targets="any", splash=True, cat="ranged", hp="low"),
    "firecracker-evolution": U("firecracker", 3, targets="any", splash=True, cat="ranged", hp="low"),
    "royal-delivery": U("royal-delivery", 3, kind="spell", cat="spell"),
    "tombstone": U("tombstone", 3, kind="building", cat="building"),
    "mega-minion": U("mega-minion", 3, air=True, targets="any", cat="air_single", hp="mid"),
    "dart-goblin": U("dart-goblin", 3, targets="any", cat="ranged", hp="low"),
    "earthquake": U("earthquake", 3, kind="spell", cat="spell"),
    "elixir-golem-big": U("elixir-golem", 3, targets="buildings", cat="bt_tank", hp="high"),
    "elixir-golem-mid": U("elixir-golem", 0, targets="buildings", kind="spawn", cat="bt_tank"),
    "elixir-golem-small": U("elixir-golem", 0, targets="buildings", kind="spawn", cat="minor"),
    "goblin-barrel": U("goblin-barrel", 3, kind="spell", cat="spell"),
    "guard": U("guards", 3, targets="ground", cat="swarm_g", hp="low"),
    "clone": U("clone", 3, kind="spell", cat="spell"),
    "tornado": U("tornado", 3, kind="spell", cat="spell"),
    "miner": U("miner", 3, targets="ground", cat="melee_tank", hp="mid"),
    "princess": U("princess", 3, targets="any", splash=True, cat="ranged", hp="low"),
    "ice-wizard": U("ice-wizard", 3, targets="any", splash=True, cat="ranged", hp="mid"),
    "royal-ghost": U("royal-ghost", 3, targets="ground", splash=True, cat="splash_melee", hp="mid"),
    "bandit": U("bandit", 3, targets="ground", cat="melee_tank", hp="mid"),
    "fisherman": U("fisherman", 3, targets="ground", cat="melee_tank", hp="mid"),
    "little-prince": U("little-prince", 3, targets="any", cat="ranged", hp="mid"),
    "royal-guardian": U("little-prince", 0, kind="spawn", targets="ground", cat="melee_tank"),
    "goblin-ball": U("goblin-ball", 0, kind="spawn", cat="minor"),
    # --- 4 elixir ---
    "skeleton-dragon": U("skeleton-dragons", 4, air=True, targets="any", splash=True, cat="swarm_a", hp="mid"),
    "mortar": U("mortar", 4, kind="building", targets="ground", splash=True, cat="siege"),
    "mortar-evolution": U("mortar", 4, kind="building", targets="ground", splash=True, cat="siege"),
    "tesla": U("tesla", 4, kind="building", targets="any", cat="building"),
    "tesla-evolution": U("tesla", 4, kind="building", targets="any", cat="building"),
    "tesla-evolution-shock": U("tesla", 0, kind="ui", cat="ui"),
    "fireball": U("fireball", 4, kind="spell", cat="spell"),
    "mini-pekka": U("mini-pekka", 4, targets="ground", cat="melee_tank", hp="mid"),
    "musketeer": U("musketeer", 4, targets="any", cat="ranged", hp="mid"),
    "goblin-cage": U("goblin-cage", 4, kind="building", cat="building"),
    "goblin-brawler": U("goblin-cage", 0, kind="spawn", targets="ground", cat="melee_tank"),
    "valkyrie": U("valkyrie", 4, targets="ground", splash=True, cat="splash_melee", hp="high"),
    "valkyrie-evolution": U("valkyrie", 4, targets="ground", splash=True, cat="splash_melee", hp="high"),
    "battle-ram": U("battle-ram", 4, targets="buildings", cat="bt_fast", hp="mid"),
    "battle-ram-evolution": U("battle-ram", 4, targets="buildings", cat="bt_fast", hp="mid"),
    "bomb-tower": U("bomb-tower", 4, kind="building", targets="ground", splash=True, cat="building"),
    "bomb": U("bomb", 0, kind="spawn", cat="minor"),
    "flying-machine": U("flying-machine", 4, air=True, targets="any", cat="air_single", hp="mid"),
    "hog-rider": U("hog-rider", 4, targets="buildings", cat="bt_fast", hp="mid"),
    "battle-healer": U("battle-healer", 4, targets="ground", cat="melee_tank", hp="high"),
    "furnace": U("furnace", 4, kind="building", cat="building"),
    "zappy": U("zappies", 4, targets="any", cat="ranged", hp="low"),
    "baby-dragon": U("baby-dragon", 4, air=True, targets="any", splash=True, cat="air_single", hp="mid"),
    "dark-prince": U("dark-prince", 4, targets="ground", splash=True, cat="splash_melee", hp="mid"),
    "freeze": U("freeze", 4, kind="spell", cat="spell"),
    "poison": U("poison", 4, kind="spell", cat="spell"),
    "hunter": U("hunter", 4, targets="any", splash=True, cat="ranged", hp="mid"),
    "goblin-drill": U("goblin-drill", 4, kind="building", cat="bt_fast"),
    "electro-wizard": U("electro-wizard", 4, targets="any", cat="ranged", hp="mid"),
    "inferno-dragon": U("inferno-dragon", 4, air=True, targets="any", cat="air_single", hp="mid"),
    "phoenix-big": U("phoenix", 4, air=True, targets="any", splash=True, cat="air_single", hp="mid"),
    "phoenix-egg": U("phoenix", 0, kind="spawn", cat="minor"),
    "phoenix-small": U("phoenix", 0, air=True, kind="spawn", targets="any", cat="air_single"),
    "magic-archer": U("magic-archer", 4, targets="any", cat="ranged", hp="mid"),
    "lumberjack": U("lumberjack", 4, targets="ground", cat="melee_tank", hp="mid"),
    "night-witch": U("night-witch", 4, targets="ground", cat="melee_tank", hp="mid"),
    "mother-witch": U("mother-witch", 4, targets="any", cat="ranged", hp="low"),
    "hog": U("royal-hogs", 5, targets="buildings", cat="bt_fast", hp="low"),
    "golden-knight": U("golden-knight", 4, targets="ground", cat="splash_melee", hp="high"),
    "skeleton-king": U("skeleton-king", 4, targets="ground", splash=True, cat="splash_melee", hp="high"),
    "mighty-miner": U("mighty-miner", 4, targets="ground", cat="melee_tank", hp="high"),
    "rascal-boy": U("rascals", 5, targets="ground", cat="melee_tank", hp="high"),
    "rascal-girl": U("rascals", 0, kind="spawn", targets="any", cat="ranged", hp="low"),
    # --- 5+ elixir ---
    "giant": U("giant", 5, targets="buildings", cat="bt_tank", hp="high"),
    "goblin-hut": U("goblin-hut", 5, kind="building", cat="building"),
    "inferno-tower": U("inferno-tower", 5, kind="building", targets="any", cat="building"),
    "wizard": U("wizard", 5, targets="any", splash=True, cat="ranged", hp="mid"),
    "royal-hog": U("royal-hogs", 5, targets="buildings", cat="bt_fast", hp="low"),
    "witch": U("witch", 5, targets="any", splash=True, cat="ranged", hp="mid"),
    "balloon": U("balloon", 5, air=True, targets="buildings", cat="bt_air", hp="high"),
    "prince": U("prince", 5, targets="ground", cat="melee_tank", hp="high"),
    "electro-dragon": U("electro-dragon", 5, air=True, targets="any", cat="air_single", hp="mid"),
    "bowler": U("bowler", 5, targets="ground", splash=True, cat="splash_melee", hp="high"),
    "executioner": U("executioner", 5, targets="any", splash=True, cat="ranged", hp="mid"),
    "axe": U("executioner", 0, kind="ui", cat="ui"),
    "cannon-cart": U("cannon-cart", 5, targets="ground", cat="melee_tank", hp="high"),
    "ram-rider": U("ram-rider", 5, targets="buildings", cat="bt_fast", hp="high"),
    "graveyard": U("graveyard", 5, kind="spell", cat="spell"),
    "archer-queen": U("archer-queen", 5, targets="any", cat="ranged", hp="high"),
    "monk": U("monk", 5, targets="ground", cat="melee_tank", hp="high"),
    "royal-giant": U("royal-giant", 6, targets="buildings", cat="bt_tank", hp="high"),
    "royal-giant-evolution": U("royal-giant", 6, targets="buildings", cat="bt_tank", hp="high"),
    "elite-barbarian": U("elite-barbarians", 6, targets="ground", cat="melee_tank", hp="high"),
    "rocket": U("rocket", 6, kind="spell", cat="spell"),
    "barbarian-hut": U("barbarian-hut", 6, kind="building", cat="building"),
    "elixir-collector": U("elixir-collector", 6, kind="building", cat="building"),
    "giant-skeleton": U("giant-skeleton", 6, targets="ground", cat="melee_tank", hp="high"),
    "lightning": U("lightning", 6, kind="spell", cat="spell"),
    "goblin-giant": U("goblin-giant", 6, targets="buildings", cat="bt_tank", hp="high"),
    "x-bow": U("x-bow", 6, kind="building", targets="ground", cat="siege"),
    "sparky": U("sparky", 6, targets="ground", splash=True, cat="splash_melee", hp="high"),
    "pekka": U("pekka", 7, targets="ground", cat="melee_tank", hp="high"),
    "electro-giant": U("electro-giant", 7, targets="buildings", cat="bt_tank", hp="high"),
    "mega-knight": U("mega-knight", 7, targets="ground", splash=True, cat="splash_melee", hp="high"),
    "lava-hound": U("lava-hound", 7, air=True, targets="buildings", cat="bt_air", hp="high"),
    "lava-pup": U("lava-hound", 0, air=True, kind="spawn", targets="any", cat="swarm_a", hp="low"),
    "golem": U("golem", 8, targets="buildings", cat="bt_tank", hp="high"),
    "golemite": U("golem", 0, kind="spawn", targets="buildings", cat="bt_tank", hp="mid"),
}

# these cards come in groups, one play = several detections
GROUP_CARDS = {
    "skeletons": 3, "skeleton-army": 15, "goblins": 4, "spear-goblins": 3, "bats": 5, "minions": 3,
    "minion-horde": 6, "barbarians": 5, "elite-barbarians": 2, "guards": 3, "archers": 2,
    "royal-hogs": 4, "wall-breakers": 2, "skeleton-dragons": 2, "zappies": 3, "rascals": 3,
}


def info(cls_name: str) -> Unit:
    return UNITS.get(cls_name, U(cls_name, 0, cat="support"))


# which of our cards can actually hit each category
CAN_ANSWER = {
    "bt_tank": ["cannon", "musketeer", "ice_golem", "skeletons", "ice_spirit"],
    "bt_fast": ["cannon", "ice_spirit", "skeletons", "ice_golem", "musketeer", "the_log"],
    "bt_air": ["musketeer", "cannon", "ice_spirit", "fireball"],
    "melee_tank": ["skeletons", "ice_golem", "cannon", "ice_spirit", "musketeer"],
    "splash_melee": ["cannon", "ice_golem", "musketeer", "ice_spirit"],  # cannon only vs sparky
    "ranged": ["fireball", "the_log", "ice_golem", "musketeer", "skeletons", "ice_spirit"],
    "swarm_g": ["the_log", "ice_spirit", "fireball", "musketeer", "ice_golem"],
    "swarm_a": ["ice_spirit", "musketeer", "fireball"],
    "air_single": ["musketeer", "ice_spirit", "fireball"],
    "siege": ["hog_rider", "fireball", "ice_golem"],
    "building": [],
    "minor": [],
    "spell": [],
}
