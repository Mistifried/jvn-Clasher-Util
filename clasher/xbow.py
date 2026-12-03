# x-bow deck playbook, reuses most of Hog26
# xbow at the bridge of one lane only when it's safe, keep hitting that lane

from __future__ import annotations

from .deck import CARDS
from .playbook import (OUR_KING, OUR_TOWER, Action, Hog26, View, dist, lane_of, musk_safe, other, plant,
                       toward_center)
from .tracker import REGEN

XB_CARDS = ("x_bow", "tesla", "knight", "ice_wizard", "little_prince", "skeletons", "fireball", "the_log")
LIFETIME = {"x_bow": 30.0, "tesla": 30.0}


def xbow_spot(lane):      # at the bridge, reaches the princess tower (my spot ~(4,18))
    return (3.5 if lane == "left" else 14.5), 18.0


def tesla_guard(lane):    # next to the xbow toward the centre by the river (my spots (6,18)-(9,18))
    return (6.5 if lane == "left" else 11.5), 18.5


def behind_tower(lane):   # ranged support: inner side behind the crown tower
    return (5.5 if lane == "left" else 12.5), 27.0


class XBow(Hog26):
    ANSWERS = {c: list(XB_CARDS) for c in ("bt_tank", "bt_fast", "bt_air", "melee_tank", "splash_melee", "ranged",
                                           "swarm_g", "swarm_a", "air_single", "siege")}
    WINCON = "x_bow"
    ALWAYS_OK = XB_CARDS

    def __init__(self, learner=None):
        super().__init__(learner)
        self.mem.built = {}          # card -> (t, lane, tile) of our buildings
        self.mem.xbow_lane = None

    # --- our buildings (from memory, detector misreads skins) ---
    def built(self, v: View, card: str, lane: str | None = None):
        b = self.mem.built.get(card)
        if not b or v.t - b[0] > LIFETIME[card]:
            return None
        if lane and b[1] != lane:
            return None
        return b

    def on_played(self, a: Action, now: float):
        if a.card in LIFETIME:
            self.mem.built[a.card] = (now, lane_of(a.tile[0]), a.tile)

    def mine_alive(self, v, name, lane=None, near=None, r=4.0):
        card = name.replace("-", "_")
        if card in LIFETIME:
            return self.built(v, card, lane) is not None
        return super().mine_alive(v, name, lane, near, r)

    # --- defence ---
    def tesla_lure(self, v: View, t, max_d=14.0):
        if not self.can(v, "tesla") or self.built(v, "tesla"):
            return None
        spot, dc, dt = self.best_cannon_spot(v, t)
        if spot and self.cannon_lure(v, t, spot, max_d=max_d):
            return "tesla", spot, f"tesla lure y={spot[1]:.1f} (tesla {dc:.1f} < tower {dt:.1f} tiles)"
        return None

    def vs_bt_tank(self, v: View, t):
        px, py = self.pred(t)
        if py < 6.0:
            return None
        if t.answered == 0:
            r = self.tesla_lure(v, t, max_d=20.0)
            if r:
                return r
        if py >= 17.5 and self.can(v, "little_prince") and not self.mine_alive(v, "little-prince", t.lane):
            return "little_prince", behind_tower(t.lane), "little prince shreds the tank from behind the tower"
        if py >= 19.0 and self.can(v, "skeletons") and not self.splash_near(v, (px, py + 1)):
            return "skeletons", (toward_center(px, 1), min(py + 0.5, 30.5)), "skeletons dps on the tank"
        if py >= 19.0 and self.can(v, "knight"):
            return "knight", (px, min(py + 1.0, 30.5)), "knight dps on the tank"
        return None

    def vs_bt_fast(self, v: View, t):
        px, py = self.pred(t, 1.0)
        if t.answered == 0:
            r = self.tesla_lure(v, t, max_d=12.0)
            if r:
                return r
        if py < 16.5:
            return None
        if t.u.card in ("royal-hogs", "wall-breakers") and self.can(v, "the_log"):
            lx, ly = self.pred(t, 0.6)
            return "the_log", (lx, min(ly + 1.5, 27.0)), "log the group"
        if self.can(v, "skeletons") and not self.splash_near(v, self.in_front(t, 1.0)):
            return "skeletons", self.in_front(t, 1.0, pull=1.0), "skeletons block its path"
        if self.can(v, "knight"):
            return "knight", self.in_front(t, 1.5, pull=1.0), "knight in its path"
        return None

    def vs_bt_air(self, v: View, t):
        px, py = self.pred(t)
        if py < 9:
            return None
        lane = t.lane
        if t.answered == 0 and self.can(v, "tesla") and not self.built(v, "tesla") and \
                self.cannon_lure(v, t, plant(lane, 4, 1)):
            return "tesla", plant(lane, 4, 1), "tesla 4-1 pulls the balloon off the tower"
        if self.can(v, "ice_wizard") and not self.mine_alive(v, "ice-wizard", lane):
            return "ice_wizard", (OUR_TOWER[lane][0] + (1.5 if lane == "left" else -1.5), 23.0), \
                "ice wizard slows the balloon in front of the tower"
        if self.can(v, "little_prince") and not self.mine_alive(v, "little-prince", lane):
            return "little_prince", behind_tower(lane), "little prince on the balloon"
        if py >= 17 and self.can(v, "fireball"):
            return "fireball", self.pred(t, self.SPELL_LEAD), "fireball the balloon before it drops"
        return None

    def vs_melee_tank(self, v: View, t):
        px, py = self.pred(t)
        if py < 15.0:
            return None
        if self.can(v, "knight"):
            return "knight", self.in_front(t, 1.5, pull=1.0), "knight tanks it"
        if py >= 17.5 and self.can(v, "skeletons") and not self.splash_near(v, self.in_front(t, 1.5)):
            return "skeletons", self.in_front(t, 1.5, pull=1.0), "skeletons distract it"
        if t.u.hp == "high" and self.can(v, "tesla") and not self.built(v, "tesla"):
            return "tesla", (toward_center(px, 2.5), min(max(py + 3.0, 19.5), 23.5)), "tesla behind it"
        if self.can(v, "little_prince") and not self.mine_alive(v, "little-prince", t.lane):
            return "little_prince", behind_tower(t.lane), "little prince from range"
        return None

    def vs_splash_melee(self, v: View, t):
        px, py = self.pred(t)
        if py < 15.0:
            return None
        if self.can(v, "knight"):
            return "knight", self.in_front(t, 1.5, pull=1.0), "knight tanks the splash unit"
        if self.can(v, "tesla") and not self.built(v, "tesla"):
            return "tesla", (toward_center(px, 2.5), min(max(py + 3.0, 19.5), 23.5)), "tesla on the splash unit"
        if self.can(v, "little_prince") and not self.mine_alive(v, "little-prince", t.lane):
            return "little_prince", behind_tower(t.lane), "little prince out of splash range"
        return None

    def vs_ranged(self, v: View, t):
        px, py = self.pred(t, 0.8)
        if py < 17.0:
            return None
        if t.u.hp == "low" and not t.u.air and self.can(v, "the_log"):
            return "the_log", (px, min(py + 1.5, 27.0)), "log the ranged unit"
        if not t.u.air and self.can(v, "knight"):
            return "knight", (px, min(py + 1.0, 28.0)), "knight onto the ranged unit"
        if not t.u.splash and not t.u.air and self.can(v, "skeletons"):
            return "skeletons", (px, min(py + 0.8, 30.5)), "skeletons onto the ranged unit"
        if self.can(v, "little_prince") and not self.mine_alive(v, "little-prince", t.lane):
            return "little_prince", behind_tower(t.lane), "little prince duels it"
        return None

    def vs_swarm_g(self, v: View, t):
        grp = self.group_of(v, t)
        preds = [self.pred(g, 0.6) for g in grp]
        cy = max(p[1] for p in preds)
        cx = sum(p[0] for p in preds) / len(preds)
        if cy < 13.5 or cy > 27.0:
            return None
        if (sum(g.value for g in grp) >= 2.0 or len(grp) >= 3) and self.can(v, "the_log"):
            return "the_log", (cx, min(cy + 1.5, 27.5)), f"log ground swarm x{len(grp)}"
        if cy >= 17 and self.can(v, "ice_wizard") and not self.mine_alive(v, "ice-wizard", t.lane):
            return "ice_wizard", (cx, min(cy + 3.0, 28.0)), "ice wizard splashes the swarm"
        return None

    def vs_swarm_a(self, v: View, t):
        grp = self.group_of(v, t)
        px, py = self.pred(t, 1.2)
        if py < 14:
            return None
        if t.u.card == "minion-horde" and self.can(v, "fireball"):
            pts = [self.pred(g, self.SPELL_LEAD) for g in grp]
            return "fireball", (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)), "fireball the horde"
        if self.can(v, "ice_wizard") and not self.mine_alive(v, "ice-wizard", t.lane):
            return "ice_wizard", (px, min(py + 3.5, 28.0)), f"ice wizard splashes the {t.u.card}"
        if self.can(v, "little_prince") and not self.mine_alive(v, "little-prince", t.lane):
            return "little_prince", behind_tower(t.lane), f"little prince on the {t.u.card}"
        if py >= 18 and self.can(v, "tesla") and not self.built(v, "tesla"):
            return "tesla", (toward_center(px, 2.0), min(py + 2.5, 23.5)), "tesla on the air swarm"
        return None

    def vs_air_single(self, v: View, t):
        px, py = self.pred(t)
        if py < 12:
            return None
        if self.can(v, "tesla") and not self.built(v, "tesla"):
            return "tesla", (toward_center(px, 2.0), min(max(py + 3.0, 19.5), 23.5)), "tesla on the air unit"
        if self.can(v, "little_prince") and not self.mine_alive(v, "little-prince", t.lane):
            return "little_prince", behind_tower(t.lane), "little prince on the air unit"
        if self.can(v, "ice_wizard"):
            return "ice_wizard", behind_tower(t.lane), "ice wizard on the air unit"
        return None

    def king_emergency(self, v: View, ths):
        if not v.towers or all(v.towers.get(f"my_{s}") is not None for s in ("left", "right")):
            return None
        at_king = [t for t in ths if dist(self.pred(t), OUR_KING) <= 5.5]
        if not at_king or v.t - getattr(self.mem, "last_king_t", -99) < 1.5:
            return None
        t = max(at_king, key=lambda t: t.u.cost)
        px, py = self.pred(t)
        side = -1.5 if px < 9 else 1.5
        act = None
        if t.u.targets == "buildings" and self.can(v, "tesla") and not self.built(v, "tesla"):
            act = ("tesla", (9.0 + side * 2, 26.5), "king defence: tesla pulls it off the king")
        elif not t.u.air and self.can(v, "knight"):
            act = ("knight", (px, min(py + 0.5, 30.5)), "king defence: knight tanks on the king")
        elif not t.u.air and self.can(v, "skeletons"):
            act = ("skeletons", (px, min(py + 0.5, 30.5)), "king defence: skeletons dps")
        elif self.can(v, "little_prince"):
            act = ("little_prince", (9.0 - side * 2.5, 30.0), "king defence: little prince behind the king")
        elif self.can(v, "ice_wizard"):
            act = ("ice_wizard", (9.0 - side * 2.5, 30.0), "king defence: ice wizard behind the king")
        if not act:
            return None
        self.mem.last_king_t = v.t
        card, tile, why = act
        return Action(card, tile, f"{why} [{t.name} y={t.ty:.1f}]", answers=(t.id,),
                      meta={"kind": "def", "enemy": t.u.card, "lane": t.lane, "tag": why.split(":")[0]})

    # --- offence ---
    def bait(self, v: View):
        return None

    def xbow_lane(self, v: View) -> str:
        alive = {s: h for s in ("left", "right") if (h := v.towers.get(f"enemy_{s}"))}
        if not alive:
            return self.mem.xbow_lane or "left"
        low = min(alive, key=alive.get)
        # stay on one lane till its tower falls, unless the other's clearly lower
        cur = self.mem.xbow_lane
        if cur in alive and alive[cur] <= alive[low] + 800:
            return cur
        return low

    def protect_xbow(self, v: View):
        b = self.built(v, "x_bow")
        if not b:
            return None
        spot = b[2]
        for t in v.world.enemies(v.t):
            if t.u.kind in ("spell", "ui", "building") or t.u.cat == "minor" or not self.confirmed(v, t):
                continue
            p = self.pred(t)
            if dist(p, spot) > 6.0 or t.answered >= 2 or v.t - t.last_answer_t < 2.0:
                continue
            if not t.u.air and self.can(v, "knight"):
                return Action("knight", (p[0], min(max(p[1] + 1.0, 17.5), 20.5)), f"knight protects the x-bow [{t.name}]",
                              answers=(t.id,))
            if not t.u.air and not t.u.splash and self.can(v, "skeletons"):
                return Action("skeletons", (p[0], max(p[1] + 0.5, 17.5)), f"skeletons protect the x-bow [{t.name}]",
                              answers=(t.id,))
            if self.can(v, "tesla") and not self.built(v, "tesla"):
                return Action("tesla", tesla_guard(b[1]), f"tesla guards the x-bow [{t.name}]", answers=(t.id,))
        return None

    def attack(self, v: View):
        a = self.protect_xbow(v)
        if a:
            return a
        if not self.can(v, "x_bow") or self.built(v, "x_bow"):
            return None
        w = v.world
        e = v.elixir
        opp = w.opp_elixir if w.opp_elixir is not None else 5.0
        if self.tower_under_attack(v):
            return None
        incoming = self.push_incoming(v, min_val=3.0)
        support = [c for c in ("knight", "skeletons", "tesla") if c in v.hand]
        why = None
        # (a) they just committed 5+ elixir in the other lane or at the back
        for p in reversed(w.opp_plays[-3:]):
            if v.t - p.t < 4 and p.cost >= 5 and (p.ty <= 9 or lane_of(p.tx) != self.xbow_lane(v)):
                why = f"punish their {p.card}"
                break
        if not why and opp <= 3.0 and len(w.opp_plays) >= 3:
            why = f"they're low (~{opp:.1f})"
        if not why and v.phase != "single" and e >= 7.5:
            why = "double elixir: x-bow every chance"
        if not why and e >= 9.0:
            why = f"{e:.0f} elixir banked"
        if not why:
            return None
        # never into a push coming at us unless we keep enough to defend it
        if incoming and e - 6 < 3:
            return None
        if not support and v.phase == "single" and e < 9.5:
            return None
        lane = self.xbow_lane(v)
        if incoming == lane:
            lane = lane   # xbow at the bridge also shoots their push in this lane
        self.mem.xbow_lane = lane
        spot = xbow_spot(lane)
        act = Action("x_bow", spot, f"x-bow {lane}: {why}", meta={"kind": "hog", "lane": lane})
        left = e - 6
        if left >= 3 and "knight" in v.hand:
            act.then = Action("knight", (spot[0] + (1.0 if lane == "left" else -1.0), 17.5), "knight in front of the x-bow")
        return act

    # --- elixir ---
    def avoid_leak(self, v: View):
        ttf = self.time_to_full(v)
        if ttf > (3.0 if v.phase == "single" else 1.8):
            return None
        if v.t - self.mem.last_cycle_t < 1.5:
            return None
        lane = self.mem.xbow_lane or self.xbow_lane(v)
        # xbow at 9-10 is attack()'s job. here it's just cheap cycle
        if self.can(v, "skeletons"):
            self.mem.last_cycle_t = v.t
            return Action("skeletons", (9.0, 31.0), f"cycle skeletons behind the king (cap in {ttf:.1f}s)")
        if self.can(v, "knight") and not self.push_incoming(v, 3.0):
            self.mem.last_cycle_t = v.t
            return Action("knight", (OUR_TOWER[lane][0], 28.5), f"knight behind the {lane} tower to build a push (cap in {ttf:.1f}s)")
        if self.can(v, "little_prince") and not self.push_incoming(v, 3.0):
            self.mem.last_cycle_t = v.t
            return Action("little_prince", (9.0, 30.5), f"little prince behind the king (cap in {ttf:.1f}s)")
        if self.can(v, "the_log") and ttf <= 0.5:
            self.mem.last_cycle_t = v.t
            return Action("the_log", ((3.5 if lane == "left" else 14.5), 11.0), "log chips the tower instead of leaking")
        return None
