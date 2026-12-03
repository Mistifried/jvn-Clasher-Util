# hog 2.6 brain, pieced together from pro guides (trophycoach, hypixel, etc)
# arena is 18x32 tiles, y=0 = their back wall
# "4-3 plant" = 4 tiles back from the river, 3 in from the tower

from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass, field

from .deck import CARDS
from .tracker import REGEN, Track, World
from .learner import Learner, tag_of
from .units import CAN_ANSWER, GROUP_CARDS

RIVER_ROW = 16.0
LANE_X = {"left": 3.5, "right": 14.5}
ENEMY_TOWER = {"left": (3.5, 5.0), "right": (14.5, 5.0)}
OUR_TOWER = {"left": (3.5, 26.0), "right": (14.5, 26.0)}
OUR_KING = (9.0, 29.5)
HOG_COUNTER_BUILDINGS = {"cannon", "tesla", "inferno-tower", "bomb-tower", "tombstone", "goblin-cage", "furnace", "goblin-hut"}


def other(lane: str) -> str:
    return "right" if lane == "left" else "left"


def lane_of(x: float) -> str:
    return "left" if x < 9 else "right"


def toward_center(x: float, d: float) -> float:
    return min(x + d, 9.0) if x < 9 else max(x - d, 9.0)


def plant(lane: str, back: int, inward: int) -> tuple[float, float]:
    row = 17 + back - 1 + 0.5
    x = (5 + inward - 1 + 0.5) if lane == "left" else (12 - (inward - 1) + 0.5)
    return x, row


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# --- placements ---
def bridge(lane):            # top tile on our side of the bridge
    return LANE_X[lane], 17.5


def musk_edge(lane):         # reactive: edge, just in front of the crown tower (hypixel guide)
    return (1.5 if lane == "left" else 16.5), 23.5


def musk_safe(lane):         # just behind/inside the crown tower, safe but still reaches the cannon area
    return (5.5 if lane == "left" else 12.5), 27.0   # (or next to the king if this tower's gone)


def cannon_high(lane):       # pro spot: centre, 3 tiles below the river. pulls from both lanes vs hog/ram
    return (8.5 if lane == "left" else 9.5), 19.5


def cannon_low(lane):        # pro spot: centre right in front of the king. drop it EARLY vs slow tanks so they
    return (8.5 if lane == "left" else 9.5), 23.5   # walk the whole way under tower fire. also wakes up the king


def musk_edge_pro(lane):     # pro: outer edge just in front of the crown tower
    return (1.5 if lane == "left" else 16.5), 23.5


def musk_cover(lane):        # inner side of the crown tower, in range of the 4-3 cannon (~4.3 tiles)
    return (6.0 if lane == "left" else 12.0), 24.5   # and anything hitting the tower. 7+ from the bridge


def musk_back(lane):         # passive / push start: bottom corner
    return (1.5 if lane == "left" else 16.5), 30.5


def back_corner(lane):       # cycle spot
    return (0.5 if lane == "left" else 17.5), 31.0


def ahead(t: Track, n: float, pull: float = 0.0):
    return toward_center(t.tx, pull), min(max(t.ty + n, 17.5), 30.5)


# --- what the playbook sees ---
@dataclass
class View:
    t: float
    elixir: float
    hand: list               # 4 card names or None
    seconds_left: int | None
    phase: str               # single | double | triple
    towers: dict
    world: World
    plays_made: int


@dataclass
class Action:
    card: str
    tile: tuple
    why: str
    then: "Action | None" = None
    answers: tuple = ()      # track ids this play answers
    meta: dict = field(default_factory=dict)  # for the learner: kind/enemy/tag/lane


@dataclass
class Memory:
    last_play_t: float = 0.0
    last_hog_lane: str = "left"
    last_cycle_t: float = -99.0
    reserve_musk: bool = False
    defend_idle_since: float | None = None


class Hog26:
    ANSWERS = CAN_ANSWER          # enemy category -> our cards allowed to answer it
    WINCON = "hog_rider"
    ALWAYS_OK = ("cannon",)       # cards a handler may use against anything

    def __init__(self, learner: Learner | None = None):
        self.mem = Memory()
        self.learn = learner

    # --- helpers ---
    @staticmethod
    def can(v: View, card: str) -> bool:
        return card in v.hand and v.elixir >= CARDS[card].cost - 0.05

    @staticmethod
    def time_to_full(v: View) -> float:
        return (10 - v.elixir) / REGEN[v.phase]

    def mine_alive(self, v: View, name: str, lane: str | None = None, near=None, r: float = 4.0) -> bool:
        for t in v.world.mine(v.t, max_age=1.2):
            if t.name != name:
                continue
            if lane and t.lane != lane:
                continue
            if near and dist((t.tx, t.ty), near) > r:
                continue
            return True
        return False

    @staticmethod
    def splash_near(v: View, spot, r: float = 3.0) -> bool:
        return any(t.u.splash and not t.u.air and dist((t.tx, t.ty), spot) < r for t in v.world.enemies(v.t))

    @staticmethod
    def group_of(v: View, t: Track, r: float = 3.0) -> list[Track]:
        return [e for e in v.world.enemies(v.t) if e.u.card == t.u.card and dist((e.tx, e.ty), (t.tx, t.ty)) < r]

    # --- main ---
    def decide(self, v: View) -> Action | None:
        if v.t - self.mem.last_play_t < 0.5:
            return None
        self.mem.reserve_musk = False
        # clumped push on our side is worth more than any cheap answer, fireball it first
        a = self.spell_value(v, push_only=True)
        if a:
            return a
        a = self.defend(v)
        if a:
            self.mem.defend_idle_since = None
            return a
        # nothing useful to answer with? after 2s pressure the other lane instead
        if self.threats(v):
            if getattr(self.mem, "defend_idle_since", None) is None:
                self.mem.defend_idle_since = v.t
        else:
            self.mem.defend_idle_since = None
        if self.mem.reserve_musk and v.elixir < 4:
            return None  # an air threat needs Musketeer - save for it
        return (self.spell_value(v) or self.finish_tower(v) or self.attack(v) or self.bait(v)
                or self.avoid_leak(v))

    # --- defence ---
    TROOP_LEAD = 1.4   # tap lag + deploy time before a troop/building does anything
    SPELL_LEAD = 1.3   # tap lag + fireball flight

    def spell_threat(self, v: View) -> bool:
        return any(c in v.world.known_cards() and v.world.opp_card_available(c)
                   for c in ("poison", "fireball", "lightning", "earthquake", "rocket"))

    def tower_down(self, v: View, lane: str) -> bool:
        return bool(v.towers) and v.towers.get(f"my_{lane}") is None

    def musk_spot(self, v: View, lane: str):
        # pro spot: outer edge in front of the tower, away from a centre cannon
        if self.tower_down(v, lane):
            # king defence: next to the king on that side
            return (6.5 if lane == "left" else 11.5), 27.5
        return musk_edge_pro(lane)

    def musk_for_air(self, v: View) -> bool:
        w = v.world
        air_cards = [c for c in w.known_cards() if c in ("balloon", "lava-hound", "minion-horde", "minions",
                                                    "baby-dragon", "inferno-dragon", "skeleton-dragons",
                                                    "electro-dragon", "phoenix", "mega-minion", "flying-machine")]
        return any(w.opp_card_available(c) for c in air_cards)

    def musk_ok_vs_ground(self, v: View, lane: str) -> bool:
        if not self.musk_for_air(v):
            return True
        hp = v.towers.get(f"my_{lane}")
        return hp is not None and hp < 2500

    def confirmed(self, v: View, t: Track) -> bool:
        # spawned units only count if their card's in the deck, else it's our own unit mislabeled
        if t.u.card in v.world.opp_deck or t.u.card in v.world.known_cards():
            return True
        return t.hits >= 3 and t.conf_sum / t.hits >= 0.65

    def threats(self, v: View) -> list[Track]:
        out = []
        for t in v.world.enemies(v.t):
            u = t.u
            if u.kind in ("spell", "ui") or u.cat in ("building", "minor", "spell", "ui", "siege"):
                continue
            if not self.confirmed(v, t):
                continue
            # ground units matter once they reach the bridge; air and fast units earlier
            gate = 9.0 if (u.air or u.cat == "bt_fast") else 12.5
            if t.at(self.TROOP_LEAD)[1] >= gate:
                out.append(t)
        return out

    def air_in_lane(self, v: View, lane: str) -> bool:
        return any(t.u.air and t.lane == lane and t.ty >= 6 and t.u.cat in ("bt_air", "air_single", "swarm_a")
                   for t in v.world.enemies(v.t))

    def tower_under_attack(self, v: View) -> bool:
        soon = v.elixir + 2.0 * REGEN[v.phase]
        for t in v.world.enemies(v.t):
            if t.u.cat in ("minor",) or t.u.kind in ("spell", "ui", "building"):
                continue
            if t.ty >= 19.0 and t.u.cost >= 2:
                for c in self.ANSWERS.get(t.u.cat, []):
                    if c in v.hand and c != self.WINCON and c in CARDS and CARDS[c].cost <= soon:
                        return True
        return False

    def pushes(self, v: View) -> dict:
        val = {"left": 0.0, "right": 0.0}
        for t in v.world.enemies(v.t):
            if t.u.kind in ("spell", "ui", "building") or t.u.cat in ("minor",) or not self.confirmed(v, t):
                continue
            if t.ty >= 9.5:
                val[t.lane] += t.value
        return val

    def push_incoming(self, v: View, min_val: float = 4.0) -> str | None:
        p = self.pushes(v)
        lane = max(p, key=p.get)
        return lane if p[lane] >= min_val else None

    def defend(self, v: View) -> Action | None:
        ths = self.threats(v)
        if not ths:
            return None
        pv = self.pushes(v)
        # biggest push first, then whatever is closest to our towers
        ths.sort(key=lambda t: (-pv[t.lane], -t.at(self.TROOP_LEAD)[1], -t.u.cost))
        for t in ths:
            cat = t.u.cat
            handler = getattr(self, f"vs_{cat}", None)
            if handler is None:
                continue
            # give answers time to work, but keep answering anything 4+ hitting a tower
            at_tower = self.pred(t)[1] >= 19.0 and t.u.cost >= 4
            if t.answered >= (4 if at_tower else 2) or v.t - t.last_answer_t < 2.0:
                continue
            if t.hp < 0.25 and t.u.cost <= 5:
                continue  # nearly dead - the tower finishes it
            # if the learner says this answer keeps failing, hide it and ask again
            vv, skipped = v, []
            for _ in range(3):
                res = handler(vv, t)
                if not res or res == "WAIT_MUSK":
                    break
                card, tile, why = res
                if self.learn and self.learn.bad_option(t.u.card, card, tag_of(why)):
                    skipped.append(card)
                    vv = View(**{**v.__dict__, "hand": [h if h not in skipped else None for h in v.hand]})
                    continue
                break
            if res == "WAIT_MUSK":
                self.mem.reserve_musk = True
                continue
            if res:
                card, tile, why = res
                if card not in self.ANSWERS.get(cat, []) and card not in self.ALWAYS_OK:
                    continue
                grp = self.group_of(v, t)
                note = f" (learned to avoid {skipped})" if skipped else ""
                return Action(card, tile, f"{why} [{t.name} {t.lane} y={t.ty:.1f} vy={t.vy:.1f}]{note}",
                              answers=tuple(g.id for g in grp),
                              meta={"kind": "def", "enemy": t.u.card, "tag": tag_of(why), "lane": t.lane})
        return self.king_emergency(v, ths)

    def king_emergency(self, v: View, ths: list) -> Action | None:
        # tower's down and they're on the king, throw whatever helps
        if not v.towers or all(v.towers.get(f"my_{s_}") is not None for s_ in ("left", "right")):
            return None
        at_king = [t for t in ths if dist(self.pred(t), OUR_KING) <= 5.5 and not t.u.air or
                   (t.u.air and dist(self.pred(t), OUR_KING) <= 5.0)]
        if not at_king or v.t - getattr(self.mem, "last_king_t", -99) < 1.5:
            return None
        at_king.sort(key=lambda t: -t.u.cost)
        t = at_king[0]
        px, py = self.pred(t)
        side = -1.5 if px < 9 else 1.5
        grp = self.group_of(v, t)
        act = None
        if t.u.targets == "buildings" and not t.u.air and self.can(v, "cannon") and not self.mine_alive(v, "cannon"):
            act = ("cannon", (min(max(9.0 + side * 2, 4.5), 13.5), 26.5), "king defence: cannon pulls it off the king")
        elif not t.u.air and t.u.targets != "buildings" and self.can(v, "ice_golem"):
            act = ("ice_golem", (px, min(py + 0.5, 30.5)), "king defence: ice golem tanks on the king")
        elif len(grp) >= 2 and self.can(v, "ice_spirit"):
            act = ("ice_spirit", (px, min(py + 0.3, 30.5)), "king defence: ice spirit freezes the group")
        elif not t.u.air and self.can(v, "skeletons"):
            act = ("skeletons", (px, min(py + 0.5, 30.5)), "king defence: skeletons dps")
        elif self.can(v, "musketeer") and not self.mine_alive(v, "musketeer"):
            act = ("musketeer", (9.0 - side * 2.5, 30.0), "king defence: musketeer behind the king")
        elif self.can(v, "ice_spirit"):
            act = ("ice_spirit", (px, min(py + 0.3, 30.5)), "king defence: ice spirit freeze")
        if not act:
            return None
        self.mem.last_king_t = v.t
        card, tile, why = act
        return Action(card, tile, f"{why} [{t.name} y={t.ty:.1f}]", answers=tuple(g.id for g in grp),
                      meta={"kind": "def", "enemy": t.u.card, "tag": tag_of(why), "lane": t.lane})

    # --- placement helpers ---
    def pred(self, t: Track, lead: float | None = None):
        # + how old the detection is (capture -> inference -> now)
        age = max(0.0, min(0.6, _time.time() - t.last_t))
        return t.at((self.TROOP_LEAD if lead is None else lead) + age)

    def in_front(self, t: Track, n: float, pull: float = 0.0, lead: float | None = None):
        px, py = self.pred(t, lead)
        return toward_center(px, pull), min(max(py + n, 17.5), 30.5)

    def golem_tank(self, v: View, t: Track):
        if t.u.air or t.u.targets == "buildings":
            return None
        px, py = self.pred(t)
        if not (19.0 <= py <= 25.0):
            return None
        if self.tower_down(v, t.lane):
            return toward_center(px, 2.0), min(py + 1.5, 27.0)   # pull it into the king's range
        out = -2.0 if t.lane == "left" else 2.0
        return min(max(px + out, 0.5), 17.5), min(py + 1.0, 28.0)

    def kite(self, v: View, t: Track):
        # only while the attacker's near the bridge
        if t.u.air or t.u.targets == "buildings":
            return None
        px, py = self.pred(t)
        if not (15.0 <= py <= 19.0):
            return None
        spot = (9.5 if t.lane == "left" else 8.5, 19.5)
        if dist((px, py), spot) > 5.5:
            return None
        return spot

    def best_cannon_spot(self, v: View, t: Track):
        # building-targeters go for the nearest building once across, pick the lowest spot that wins
        lane = t.lane
        my_tower = OUR_TOWER[lane]
        if v.towers.get(f"my_{lane}") is None and v.towers:   # tower gone: king is the target
            my_tower = (9.0, 29.5)
        px, py = self.pred(t)
        # where it picks a target: ground at the bridge exit, air from where it is now
        probe = (px, max(py, 17.0)) if not t.u.air else (px, max(py, 12.0))
        cx = 8.5 if lane == "left" else 9.5
        for y in (23.5, 22.5, 21.5, 20.5, 19.5):
            for x in (cx, cx - 1.0 if lane == "left" else cx + 1.0):
                d_c = dist(probe, (x, y)) - 1.0
                d_t = dist(probe, my_tower) - 1.5
                if d_c < d_t - 0.7:
                    return (x, y), d_c, d_t
        return None, None, None

    def cannon_lure(self, v: View, t: Track, spot, max_d: float = 9.0) -> bool:
        # only works if it lands before they get there
        px, py = self.pred(t)
        d = dist((px, py), spot)
        if not (3.0 <= d <= max_d) or py > spot[1] - 1.0:
            return False
        for e in v.world.enemies(v.t):
            if e.id == t.id or e.u.targets == "buildings" or e.u.kind in ("spell", "ui", "building"):
                continue
            if e.u.cost >= 3 and dist(self.pred(e), spot) < 3.5:
                return False  # dark prince / night witch / valk / e-wiz etc would just eat it
        return True

    # --- building-targeting tanks: Giant, Golem, Royal Giant, E-Giant, Goblin Giant, Elixir Golem
    def vs_bt_tank(self, v: View, t: Track):
        lane = t.lane
        px, py = self.pred(t)
        early = 5.0  # pro: drop the low-centre cannon early while the tank's still on their side
        if py < early:
            return None
        # cannon only while the pull can still work (before the tank hits the tower line)
        if t.answered == 0 and self.can(v, "cannon") and not self.mine_alive(v, "cannon"):
            with_air = any(e.u.cat == "bt_air" and e.lane == lane for e in v.world.enemies(v.t))
            if with_air:
                if self.cannon_lure(v, t, plant(lane, 4, 1)):
                    return "cannon", plant(lane, 4, 1), "cannon 4-1 lure: tank AND balloon"
            else:
                spot, dc, dt = self.best_cannon_spot(v, t)
                if spot and self.cannon_lure(v, t, spot, max_d=20.0):
                    return "cannon", spot, f"cannon lure y={spot[1]:.1f} (cannon {dc:.1f} < tower {dt:.1f} tiles)"
        if self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", lane) and \
                (self.musk_ok_vs_ground(v, lane) or self.air_in_lane(v, lane)):
            return "musketeer", self.musk_spot(v, lane), "musketeer covering cannon + tower vs tank"
        if "musketeer" in v.hand and py < 22 and self.air_in_lane(v, lane):
            return "WAIT_MUSK"
        if py >= 21.5 and self.can(v, "skeletons") and not self.splash_near(v, (px, py + 1)):
            return "skeletons", (toward_center(px, 1), min(py + 0.5, 30.5)), "skeletons dps on tank at tower"
        return None

    # --- fast building-targeters: Hog, Ram Rider, Battle Ram, Royal Hogs, Wall Breakers
    def vs_bt_fast(self, v: View, t: Track):
        lane = t.lane
        px, py = self.pred(t, 1.0)
        if t.answered == 0 and self.can(v, "cannon") and not self.mine_alive(v, "cannon"):
            spot, dc, dt = self.best_cannon_spot(v, t)
            if spot and self.cannon_lure(v, t, spot, max_d=12.0):
                return "cannon", spot, f"cannon lure vs hog-type y={spot[1]:.1f} (cannon {dc:.1f} < tower {dt:.1f})"
        if py < 16.5:
            return None
        if t.u.card in ("royal-hogs", "wall-breakers") and self.can(v, "the_log"):
            lx, ly = self.pred(t, 0.6)
            return "the_log", (lx, min(ly + 1.5, 27.0)), "log the group"
        if self.can(v, "ice_spirit"):
            return "ice_spirit", self.in_front(t, 1.0, lead=1.2), "ice spirit freeze where it will be"
        if self.can(v, "skeletons") and not self.splash_near(v, self.in_front(t, 1.0)):
            return "skeletons", self.in_front(t, 1.0, pull=1.0), "skeletons block its path"
        return None

    # --- building-targeting air: Balloon, Lava Hound, Skeleton Barrel
    def vs_bt_air(self, v: View, t: Track):
        lane = t.lane
        px, py = self.pred(t)
        if py < 9:
            return None
        if self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", lane):
            return "musketeer", self.musk_spot(v, lane), "musketeer covering cannon + tower vs air win-con"
        if self.can(v, "cannon") and not self.mine_alive(v, "cannon", lane) and self.cannon_lure(v, t, plant(lane, 4, 1)):
            return "cannon", plant(lane, 4, 1), "cannon 4-1 lure pulls the balloon off the tower"
        if py >= 19 and self.can(v, "ice_spirit"):
            return "ice_spirit", (px, min(py + 0.5, 30.5)), "ice spirit freezes balloon at tower"
        if py >= 17 and self.can(v, "fireball"):
            fx, fy = self.pred(t, self.SPELL_LEAD)
            return "fireball", (fx, fy), "fireball the balloon before it drops on the tower"
        if "musketeer" in v.hand:
            return "WAIT_MUSK"
        return None

    # --- big single-target melee: PEKKA, Mini P, Prince, Knight, Lumberjack, Miner, Bandit, E-Barbs...
    def vs_melee_tank(self, v: View, t: Track):
        lane = t.lane
        px, py = self.pred(t)
        if py < 15.0:
            return None
        spot = self.kite(v, t)
        if spot and self.can(v, "ice_golem"):
            return "ice_golem", spot, "ice golem kite to the other lane"
        spot = self.golem_tank(v, t)
        if spot and self.can(v, "ice_golem"):
            return "ice_golem", spot, "ice golem tanks beside it under tower fire"
        if t.answered == 0 and t.u.hp == "high" and self.can(v, "cannon") and not self.mine_alive(v, "cannon", lane) \
                and self.cannon_lure(v, t, cannon_low(lane), max_d=14.0) and py <= 16.5:
            return "cannon", cannon_low(lane), "cannon low-centre lures the big melee unit"
        if py >= 17.5:
            sk = self.in_front(t, 1.5, pull=1.0)
            if self.can(v, "skeletons") and not self.splash_near(v, sk):
                return "skeletons", sk, "skeletons in its path near the tower"
            if py >= 19.5 and self.can(v, "ice_spirit"):
                return "ice_spirit", self.in_front(t, 1.0, lead=1.2), "ice spirit freeze"
        if t.u.hp == "high" and py >= 17 and self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", lane) \
                and self.musk_ok_vs_ground(v, lane):
            return "musketeer", musk_safe(lane), "musketeer from safe range"
        return None

    # --- splash melee: Valk, Mega Knight, Dark Prince, Bowler, GK, Skeleton King, Sparky...
    def vs_splash_melee(self, v: View, t: Track):
        lane = t.lane
        px, py = self.pred(t)
        if py < 15.0:
            return None
        if t.name == "sparky" and t.answered == 0 and self.can(v, "cannon") and not self.mine_alive(v, "cannon") \
                and py <= 16:
            return "cannon", cannon_low(lane), "cannon same lane as sparky (pro)"
        if t.name == "sparky" and py >= 18 and self.can(v, "ice_spirit"):
            return "ice_spirit", self.in_front(t, 1.0, lead=1.2), "ice spirit resets sparky"
        spot = self.kite(v, t)
        if spot and self.can(v, "ice_golem"):
            return "ice_golem", spot, "ice golem kites splash unit to the other lane"
        spot = self.golem_tank(v, t)
        if spot and self.can(v, "ice_golem"):
            return "ice_golem", spot, "ice golem tanks splash unit beside the tower"
        if py >= 17 and self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", lane) \
                and self.musk_ok_vs_ground(v, lane):
            return "musketeer", musk_safe(lane), "musketeer out of splash range"
        return None

    # --- ranged support hitting us (otherwise a spell target, see spell_value)
    def vs_ranged(self, v: View, t: Track):
        lane = t.lane
        px, py = self.pred(t, 0.8)
        if py < 18:
            return None
        hp = v.towers.get(f"my_{lane}")
        if t.u.hp == "low" and not t.u.air and self.can(v, "the_log"):
            return "the_log", (px, min(py + 1.5, 27.0)), "log low-hp ranged"
        if not t.u.splash and t.name != "electro-wizard" and self.can(v, "skeletons"):
            return "skeletons", (px, min(py + 0.8, 30.5)), "skeletons onto non-splash ranged"
        if not t.u.air and self.can(v, "ice_golem") and not self.mine_alive(v, "ice-golem", lane):
            return "ice_golem", (px, min(py + 1.0, 28.0)), "ice golem on the ranged unit at the tower"
        if self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", lane) and \
                (self.musk_ok_vs_ground(v, lane) or (hp is not None and hp < 2500)):
            return "musketeer", musk_safe(lane), "musketeer duels ranged"
        if self.can(v, "ice_spirit"):
            return "ice_spirit", (px, min(py + 0.5, 30.5)), "ice spirit freezes the ranged unit under tower fire"
        if not t.u.air and self.can(v, "skeletons"):
            return "skeletons", (px, min(py + 0.8, 30.5)), "skeletons distract the ranged unit"
        return None

    # --- ground swarms: Skeleton Army, Goblins, Barbarians, Guards, Spear Goblins
    def vs_swarm_g(self, v: View, t: Track):
        grp = self.group_of(v, t)
        val = sum(g.value for g in grp)
        preds = [self.pred(g, 0.6) for g in grp]
        cy = max(p[1] for p in preds)
        cx = sum(p[0] for p in preds) / len(preds)
        if cy < 13.5 or cy > 27.0:
            return None
        if (val >= 2.0 or len(grp) >= 3) and self.can(v, "the_log"):
            return "the_log", (cx, min(cy + 1.5, 27.5)), f"log ground swarm x{len(grp)} ({val:.1f} elixir)"
        if t.u.card == "barbarians" and len(grp) >= 3 and self.can(v, "fireball"):
            fx, fy = self.pred(t, self.SPELL_LEAD)
            return "fireball", (fx, fy), "fireball barbarians"
        if t.u.card == "barbarians":
            spot = self.kite(v, t)
            if spot and self.can(v, "ice_golem"):
                return "ice_golem", spot, "ice golem kites barbarians"
        return None

    # --- air swarms: Bats, Minions, Horde, Skeleton Dragons, Lava Pups
    def vs_swarm_a(self, v: View, t: Track):
        lane = t.lane
        grp = self.group_of(v, t)
        px, py = self.pred(t, 1.2)
        if py < 15:
            return None
        if t.u.card == "minion-horde" or (t.u.card == "minions" and len(grp) >= 3):
            if self.can(v, "fireball"):
                pts = [self.pred(g, self.SPELL_LEAD) for g in grp]
                return "fireball", (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)), \
                    f"fireball air swarm x{len(grp)}"
        if py >= 18 and self.can(v, "ice_spirit") and t.u.hp == "low":
            return "ice_spirit", (px, min(py + 0.5, 30.5)), f"ice spirit kills {t.u.card}"
        if t.u.card in ("skeleton-dragons", "minions") and self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", lane):
            return "musketeer", musk_safe(lane), "musketeer vs air swarm"
        return None

    # --- single air: Baby Dragon, Inferno Dragon, Mega Minion, E-Dragon, Phoenix, Flying Machine
    def vs_air_single(self, v: View, t: Track):
        lane = t.lane
        px, py = self.pred(t)
        if py < 12:
            return None
        if self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", lane):
            return "musketeer", musk_safe(lane), "musketeer vs air"
        if py >= 19 and self.can(v, "ice_spirit"):
            return "ice_spirit", self.in_front(t, 0.5, lead=1.2), "ice spirit freeze/reset air"
        if "musketeer" in v.hand:
            return "WAIT_MUSK"
        return None

    # --- spells for value ---
    def spell_value(self, v: View, push_only: bool = False) -> Action | None:
        en = [t for t in v.world.enemies(v.t) if t.u.kind not in ("spell", "ui", "building")
              and t.u.cost > 0 and self.confirmed(v, t)]
        if not en:
            return None
        incoming = self.push_incoming(v)
        best = None
        if self.can(v, "fireball"):
            for c in en:
                center = self.pred(c, self.SPELL_LEAD)
                if center[1] < 3:
                    continue
                inside = [e for e in en if dist(self.pred(e, self.SPELL_LEAD), center) <= 2.5]
                kill = {"low": 1.0, "mid": 0.6, "high": 0.15}
                val = sum(e.value * kill[e.u.hp] for e in inside)
                for side, pos in ENEMY_TOWER.items():
                    if dist(center, pos) <= 3.0 and v.towers.get(f"enemy_{side}"):
                        val += 1.0
                defensive = center[1] >= 12  # hitting the push itself
                if incoming and not defensive:
                    continue  # don't fireball the back line while a push is coming at us
                if not defensive:
                    # their side: only a big sure payoff, and keep enough for the next push
                    tank_left = any(c in v.world.known_cards() and v.world.opp_card_available(c)
                                    for c in ("giant", "golem", "royal-giant", "balloon", "lava-hound",
                                              "electro-giant", "goblin-giant", "pekka", "mega-knight"))
                    if v.elixir - 4 < (5 if tank_left else 4):
                        continue
                if push_only and (not defensive or len(inside) < 2):
                    continue
                need = (5.0 if push_only else 4.0) if defensive else 6.0
                if val >= need and (best is None or val > best[0]):
                    best = (val, "fireball", center, inside)
        if best is None and not push_only and self.can(v, "the_log"):
            for c in en:
                cx, cy = self.pred(c, 0.6)
                if cy < 8 or cy > 27:
                    continue
                hit = [e for e in en if not e.u.air and e.u.hp == "low"
                       and abs(self.pred(e, 0.6)[0] - cx) <= 2.0 and cy - 10 <= self.pred(e, 0.6)[1] <= cy + 1.5]
                val = sum(e.value for e in hit)
                if incoming and cy < 12:
                    continue
                if val >= 3.0 and (best is None or val > best[0]):
                    best = (val, "the_log", (cx, min(cy + 1.5, 27.5)), hit)
        if best:
            val, card, spot, inside = best
            names = ",".join(sorted({e.name for e in inside}))
            return Action(card, spot, f"{card} for value {val:.1f} [{names}]", answers=tuple(e.id for e in inside))
        return None

    def finish_tower(self, v: View) -> Action | None:
        # last 20s: lowest tower decides ties, throw spells at their weakest
        alive = {s_: v.towers.get(f"enemy_{s_}") for s_ in ("left", "right") if v.towers.get(f"enemy_{s_}")}
        if alive and v.seconds_left is not None and v.seconds_left <= 20 and v.phase != "single":
            side = min(alive, key=alive.get)
            if self.can(v, "fireball"):
                return Action("fireball", ENEMY_TOWER[side], f"endgame: fireball the {side} tower ({alive[side]})")
            if self.can(v, "the_log"):
                return Action("the_log", (LANE_X[side], 10.0), f"endgame: log the {side} tower ({alive[side]})")
        if self.push_incoming(v):
            return None
        # spell tower dmg is nerfed: fireball ~200-250, log ~50-60. rough, change later
        for side in ("left", "right"):
            hp = v.towers.get(f"enemy_{side}")
            if not hp:
                continue
            if hp <= 55 and self.can(v, "the_log"):
                return Action("the_log", (LANE_X[side], 10.0), f"log finishes {side} tower ({hp})")
            if hp <= 220 and self.can(v, "fireball"):
                return Action("fireball", ENEMY_TOWER[side], f"fireball finishes {side} tower ({hp})")
        return None

    # --- offence ---
    def target_lane(self, v: View, prefer: str | None = None) -> str:
        if prefer:
            return prefer
        hp = {s: v.towers.get(f"enemy_{s}") for s in ("left", "right")}
        alive = {s: h for s, h in hp.items() if h}
        # avoid the lane their defensive building is in
        blocked = {lane_of(t.tx) for t in v.world.enemies(v.t, 1.5) if t.u.card in HOG_COUNTER_BUILDINGS}
        cands = [s for s in alive if s not in blocked] or list(alive) or [self.mem.last_hog_lane]
        return min(cands, key=lambda s: alive.get(s, 9999))

    def hog_counters(self, v: View) -> list[str]:
        from .units import UNITS
        w = v.world
        out = [c for c in w.known_cards() if c in HOG_COUNTER_BUILDINGS]
        if self.learn:
            out += [c for c in self.learn.likely_hog_defenders() if c in w.known_cards() and c not in out]
        return out

    def bait(self, v: View) -> Action | None:
        # ice golem at the bridge makes them spend their hog counter
        w = v.world
        counters = [c for c in self.hog_counters(v) if w.opp_card_available(c)]
        if not counters or not self.can(v, "ice_golem") or "hog_rider" not in v.hand:
            return None
        if v.elixir < 7 or self.push_incoming(v) or self.tower_under_attack(v):
            return None
        if v.t - self.mem.last_cycle_t < 4:
            return None
        lane = self.target_lane(v)
        self.mem.last_cycle_t = v.t
        return Action("ice_golem", bridge(lane), f"bait: ice golem at the {lane} bridge to pull out their {counters[0]}",
                      meta={"kind": "bait", "lane": lane})

    def attack(self, v: View) -> Action | None:
        if not self.can(v, "hog_rider"):
            return None
        w = v.world
        opp = w.opp_elixir if w.opp_elixir is not None else 5.0
        e = v.elixir
        why, lane = None, None
        # defend first. exception: big push one lane + we can still hold it = punish other lane
        idle = getattr(self.mem, "defend_idle_since", None)
        # only if we keep enough for their next card (they can afford a 5 cost win con)
        stuck = idle is not None and v.t - idle >= 2.0 and (e >= 8 or (e >= 6 and opp <= 4.0))
        if self.tower_under_attack(v) and not stuck:
            return None
        incoming = self.push_incoming(v)
        if incoming:
            pv = self.pushes(v)[incoming]
            on_our_side = [t for t in self.threats(v) if t.answered == 0 and self.pred(t)[1] >= 16.0]
            keep = 4.0 if pv >= 6 else 3.0
            if (on_our_side and not stuck) or e - 4 < keep:
                return None
            why, lane = f"opposite-lane pressure vs {pv:.0f}-elixir push (keeping {e - 4:.0f})", other(incoming)

        if stuck and not why:
            ths = self.threats(v)
            if ths:
                why, lane = "nothing left to defend with: pressure the other lane", other(ths[0].lane)
        # (a) counter-push behind a surviving defender heading up a lane
        for t in w.mine(v.t):
            if t.name in ("musketeer", "ice-golem") and t.ty <= 22 and t.vy < -0.2:
                why, lane = f"counter-push behind {t.name}", t.lane
                break
        # (b) punish: they are low, or they just dropped a tank at their back
        if not why:
            for p in reversed(w.opp_plays[-3:]):
                if v.t - p.t < 4 and p.cost >= 5 and p.ty <= 9:
                    why, lane = f"punish {p.card} at the back", other(lane_of(p.tx))
                    break
        # only trust a low estimate once we've tracked a few of their plays
        if not why and opp <= 2.0 and len(w.opp_plays) >= 3:
            why = f"punish: opponent ~{opp:.1f} elixir"
        # (c) elixir lead, (d) double elixir, (e) about to cap
        # (c) their hog counter is in their last 4, so not in hand
        counters = self.hog_counters(v)
        if not why and counters and all(not w.opp_card_available(c) for c in counters):
            why = f"their hog counters {counters} are out of cycle"
        # hog into an inferno is still +1 for us (5 to stop 4)
        if not why and counters == ["inferno-tower"] and e >= 6:
            why = "hog into inferno tower: +1 elixir trade"
        if not why and e - opp >= 2.5:
            why = f"elixir lead {e:.1f} vs ~{opp:.1f}"
        if not why and v.phase != "single" and e >= 6:
            why = "double elixir: hog every cycle"
        if not why and e >= 8:
            why = f"{e:.0f} elixir banked: hog every cycle"
        if not why and self.time_to_full(v) <= 3.5:
            why = "spending before cap"
        # siege on their side: hog the lane it's in
        for t in w.enemies(v.t, 1.5):
            if t.u.cat == "siege":
                why, lane = f"hog the {t.name}", t.lane
        if not why:
            return None
        if v.plays_made == 0 and not ("ice_golem" in v.hand or "skeletons" in v.hand or "ice_spirit" in v.hand):
            return None  # pro openers only lead hog with a partner
        # learned: cards this guy stops hog with. if one's in hand, wait
        if self.learn:
            blockers = [c for c in self.learn.likely_hog_defenders() if w.opp_card_available(c)]
            forced = ("punish" in why or "cap" in why or "out of cycle" in why or "double" in why)
            if blockers and not forced and e < 7:
                return None

        # keep enough to defend their answer: 3 for a cannon, 4 if they run an air win con
        reserve = 2.0 if v.phase == "single" else 1.0
        if w.opp_has_seen("balloon", "lava-hound") and "musketeer" in v.hand:
            reserve = 4.0
        if opp <= 2.0 and len(w.opp_plays) >= 3:
            reserve = 1.0
        if e - 4 < reserve and self.time_to_full(v) > 3.5:
            return None

        # low enemy tower is the whole game, every hog goes there (unless hogging a siege)
        low = {s_: h for s_ in ("left", "right") if (h := v.towers.get(f"enemy_{s_}")) and h <= 1200}
        if low and "hog the" not in why:
            side = min(low, key=low.get)
            if lane != side:
                why += f" (focus the {side} tower at {low[side]})"
            lane = side
        lane = self.target_lane(v, lane)
        # learned: lane keeps doing nothing and the other's better = switch
        if self.learn and "punish" not in why and "counter-push" not in why and "hog the" not in why \
                and "focus the" not in why and not low:
            here, there = self.learn.hog_lane_score(lane), self.learn.hog_lane_score(other(lane))
            if here is not None and there is not None and there > here + 0.3 and v.towers.get(f"enemy_{other(lane)}"):
                lane, why = other(lane), why + " (learned: better lane)"
        spot = bridge(lane)
        self.mem.last_hog_lane = lane
        hog = Action("hog_rider", spot, f"hog {lane}: {why}", meta={"kind": "hog", "lane": lane})
        left = e - 4 - reserve
        # pig push partners (hypixel): spirit same tile first, skellies beside, ice golem in front
        if left >= 1 and "ice_spirit" in v.hand:
            return Action("ice_spirit", spot, "ice spirit leads the hog", then=hog)
        if left >= 1 and "skeletons" in v.hand:
            hog.then = Action("skeletons", (spot[0] + (1 if lane == "left" else -1), spot[1]), "skeletons beside hog")
            return hog
        if left >= 2 and "ice_golem" in v.hand and (opp <= 3 or v.phase != "single"):
            return Action("ice_golem", spot, "ice golem tanks for the hog", then=hog)
        return hog

    # --- elixir ---
    def avoid_leak(self, v: View) -> Action | None:
        ttf = self.time_to_full(v)
        if ttf > (3.5 if v.phase == "single" else 2.0):
            return None
        if v.t - self.mem.last_cycle_t < 1.5:
            return None
        incoming = self.push_incoming(v, min_val=3.0)
        if incoming:
            # spend on the push we can already see coming, not a blind pre-place
            kinds = {t.u.cat for t in v.world.enemies(v.t) if t.lane == incoming and t.ty >= 6}
            if self.can(v, "musketeer") and not self.mine_alive(v, "musketeer", incoming) and \
                    kinds & {"bt_tank", "bt_air", "air_single", "swarm_a", "ranged"}:
                self.mem.last_cycle_t = v.t
                return Action("musketeer", musk_safe(incoming), f"musketeer behind tower for the {incoming} push (cap in {ttf:.1f}s)")
            for card in ("skeletons", "ice_spirit"):
                if self.can(v, card):
                    self.mem.last_cycle_t = v.t
                    return Action(card, (LANE_X[incoming], 29.5), f"{card} behind the {incoming} tower for the push (cap in {ttf:.1f}s)")
        lane = other(self.mem.last_hog_lane)
        # our own cycle: cheapest card first gets hog back
        for card in ("ice_spirit", "skeletons"):
            if self.can(v, card):
                self.mem.last_cycle_t = v.t
                return Action(card, back_corner(lane), f"cycle {card} at the back (cap in {ttf:.1f}s)")
        # bigger spends only right before capping, or when they're low
        opp = v.world.opp_elixir if v.world.opp_elixir is not None else 5.0
        if ttf > 1.0 and opp > 5.0 and v.phase == "single":
            return None
        # ice golem at the bridge: cheap pressure that cycles to hog
        if self.can(v, "ice_golem") and not incoming:
            self.mem.last_cycle_t = v.t
            hog_lane = self.target_lane(v)
            return Action("ice_golem", bridge(hog_lane), f"ice golem at the {hog_lane} bridge: pressure + cycle (cap in {ttf:.1f}s)")
        # musk at the back to start a push, never as a blind defense
        if self.can(v, "musketeer") and "hog_rider" not in v.hand and not self.musk_for_air(v) \
                and not self.spell_threat(v):
            self.mem.last_cycle_t = v.t
            return Action("musketeer", musk_back(self.mem.last_hog_lane), "musketeer at the back to build a push")
        # log the tower for chip + cycle, unless they run ground swarms we'll need it for
        swarmy = any(c in v.world.known_cards() for c in ("skeleton-army", "goblins", "goblin-gang", "goblin-barrel",
                                                      "princess", "dart-goblin", "spear-goblins", "barbarians", "guards"))
        if self.can(v, "the_log") and not swarmy and ttf <= 0.5:
            self.mem.last_cycle_t = v.t
            side = self.target_lane(v)
            return Action("the_log", (LANE_X[side], 11.0), f"log chips the {side} tower instead of leaking")
        return None
