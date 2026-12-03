# merge tactics bot
# python3 -m clasher.mt.run --matches 3

from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import Quartz

from ..ocr import find_exact, find_text, read_text
from ..screen import Screen
from . import comp
from .brain import Brain, Offer, Unit, star_from_price
from .data import Knowledge
from .vision import (DATA, star_from_bar, find_gold_orbs, equipment_waiting, EQUIP_SLOT, placement, SHOP_X, SHOP_Y, ShopReader, blue_bars, identify_trait_icon, is_bench, merge_arrow,
                     find_orbs, read_hud, read_unit_panel, save_trait_icon, shop_art, shop_cost, shop_empty, trait_icon,
                     unit_point)

LOGS = DATA / "logs"
EQUIP_XY = (0.252, 0.855)            # equipment item waiting in the box above the first shop card
BADGE_XY = (0.925, 0.655)   # ruler crown badge (n/m) above our HP bar
FRONT_Y, BACK_Y = 0.60, 0.725        # feet y of front / back rows on our half
COLS = (0.5, 0.385, 0.615, 0.27, 0.73, 0.16, 0.84)


class Log:
    def __init__(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        base = LOGS / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir, k = base, 1
        while self.dir.exists():
            self.dir, k = base.with_name(f"{base.name}_{k}"), k + 1
        self.dir.mkdir()
        self.f = open(self.dir / "log.txt", "w")
        self.t0 = time.time()

    def __call__(self, msg):
        line = f"[{time.time() - self.t0:6.1f}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def snap(self, frame, tag):
        cv2.imwrite(str(self.dir / f"{time.time() - self.t0:07.1f}_{tag}.png"), frame)


class Bot:
    def __init__(self, s: Screen, log: Log, me: str):
        self.s, self.log, self.me = s, log, me
        self.kn = Knowledge()
        self.shop = ShopReader()
        self.brain = Brain(self.kn)
        self.round = None
        self.arranged_round = None
        self.last_phase = None
        self.hp = None
        self.round_hp = None
        self.hp_drop = 0
        self.promotions = {}
        self.team_size_cached = 6

    # --- gestures ---
    def hold_drag(self, a, b):
        ax, ay = self.s.to_screen_points(*a)
        bx, by = self.s.to_screen_points(*b)
        m = self.s._mouse
        m(Quartz.kCGEventMouseMoved, ax, ay)
        m(Quartz.kCGEventLeftMouseDown, ax, ay)
        time.sleep(0.16)
        for i in range(1, 13):
            t = i / 12
            m(Quartz.kCGEventLeftMouseDragged, ax + (bx - ax) * t, ay + (by - ay) * t)
            time.sleep(0.012)
        for _ in range(4):                 # settle on the target hex before letting go
            m(Quartz.kCGEventLeftMouseDragged, bx, by)
            time.sleep(0.03)
        m(Quartz.kCGEventLeftMouseUp, bx, by)
        time.sleep(0.2)

    def land(self, u, tgt):
        # find where it actually landed, don't trust the drop point
        time.sleep(0.25)
        bars = [b for b in blue_bars(self.s.grab()) if not is_bench(b)]
        others = [x.bar for x in self.brain.units if x is not u and x.bar]
        cand = [b for b in bars if all((b[0] - o[0]) ** 2 + (b[1] - o[1]) ** 2 > 0.03 ** 2 for o in others)]
        want = (tgt[0], tgt[1] - 0.035)
        if cand:
            b = min(cand, key=lambda b: (b[0] - want[0]) ** 2 + (b[1] - want[1]) ** 2)
            if (b[0] - want[0]) ** 2 + (b[1] - want[1]) ** 2 < 0.15 ** 2:
                u.bench, u.bar = False, b
                return b
        u.bench, u.bar = False, want
        return None

    def settled(self, frame, max_wait=1.2):
        # wait for the shop to stop sliding in
        def shop(f):
            h, w = f.shape[:2]
            return f[int((SHOP_Y - 0.08) * h):int((SHOP_Y + 0.06) * h), int(0.18 * w):int(0.78 * w)].astype("int16")
        t0 = time.time()
        prev = shop(frame)
        while time.time() - t0 < max_wait:
            time.sleep(0.12)
            f = self.s.grab()
            cur = shop(f)
            if cur.shape == prev.shape and float(abs(cur - prev).mean()) < 3:
                return f
            frame, prev = f, cur
        return frame

    def maxed(self, name):
        # 3 star needs 9 copies, so before round 3 it's a misread
        # gk's gold armor fakes the 3 star icon, never skip it before R5
        if name == "Golden Knight" and (self.round or 1) < 5:
            return False
        return bool(name) and name != "?" and (self.round or 1) >= 3 and \
            any(u.name == name and u.star >= 3 for u in self.brain.units)

    def crop_at(self, frame, pt):
        h, w = frame.shape[:2]
        x, y = int(pt[0] * w), int(pt[1] * h)
        return frame[max(y - 45, 0):y + 30, max(x - 35, 0):x + 35].astype("int16")

    @staticmethod
    def changed(a, b):
        return a.shape != b.shape or float(abs(a - b).mean()) > 12

    def reidentify_field(self, bench_too=False):
        self.brain.units = [] if bench_too else [u for u in self.brain.units if u.bench]
        self.unread = {}
        for _ in range(4):
            n = len(self.brain.units)
            self.sync(self.s.grab(), deploy=True)
            if len(self.brain.units) == n:
                break

    def at_spot(self, u, tgt):
        return u.bar and abs(unit_point(u.bar)[0] - tgt[0]) < 0.06 and abs(unit_point(u.bar)[1] - tgt[1]) < 0.035

    def inspect(self, bar):
        self.s.tap(*unit_point(bar), hold=0.06)
        self.panel_x = unit_point(bar)[0]
        for k, wait in enumerate((0.35, 0.35, 0.45)):
            if k == 2:   # first tap sometimes gets swallowed: tap again
                self.s.tap(*unit_point(bar), hold=0.08)
            time.sleep(wait)
            f = self.s.grab()
            info = read_unit_panel(f, self.kn)
            if info:
                return info, f
        self.log.snap(f, "nopanel")
        return None, f

    def close_panel(self, hud=None):
        # panel opens next to the unit, tap the castle wall on the other side of Sell
        sell = find_exact(hud.texts, "sell") if hud is not None else None
        if sell:
            x = 0.06 if sell[0] >= 0.5 else 0.94
        else:
            x = 0.06 if getattr(self, "panel_x", 0.5) >= 0.5 else 0.94
        self.close_tries = getattr(self, "close_tries", 0) + 1
        if self.close_tries % 3 == 0:      # still open after two tries: other side
            x = 1.0 - x
        self.s.tap(x, 0.40)
        time.sleep(0.2)

    # --- roster sync ---
    def sync(self, frame, deploy: bool):
        bars = blue_bars(frame)
        if not deploy:
            bars = [b for b in bars if is_bench(b)]
        pool = [u for u in self.brain.units if deploy or u.bench]
        free = list(bars)
        matched = set()
        pairs = sorted(((b[0] - u.bar[0]) ** 2 + (b[1] - u.bar[1]) ** 2, i, j)
                       for i, u in enumerate(pool) if u.bar for j, b in enumerate(bars))
        used = set()
        for d, i, j in pairs:
            if d >= 0.045 ** 2:
                break
            u = pool[i]
            if id(u) in matched or j in used:
                continue
            u.bar, u.bench = bars[j], is_bench(bars[j])
            st = star_from_bar(frame, u.bar)
            # re-read stars each sync, +1 max (gk's gold armor fakes 3 star)
            if st and st <= (u.star or 1) + 1:
                u.star = st
            used.add(j)
            matched.add(id(u))
        free = [b for j, b in enumerate(bars) if j not in used]
        # bars hide for a sec sometimes, only drop a unit after 2 missed syncs
        gone = []
        for u in pool:
            if id(u) in matched:
                u.miss = 0
            elif getattr(u, "miss", 0) >= 1 or not u.bar:
                gone.append(u)
            else:
                u.miss = getattr(u, "miss", 0) + 1
        for u in gone:
            self.brain.units.remove(u)
        new = 0
        unread = getattr(self, "unread", {}).get(self.round, [])
        todo = [b for b in free if not any(abs(b[0] - q[0]) < 0.04 and abs(b[1] - q[1]) < 0.04 for q in unread)]
        for b in todo[:3]:
            info, _ = self.inspect(b)
            self.close_panel()
            if not info or not info.name:
                self.log(f"  ? unreadable unit at {b}")
                self.unread = {self.round: unread + [b]}
                unread = self.unread[self.round]
                self.brain.units.append(Unit("?", 1, b, is_bench(b)))
                break                          # panels aren't opening yet (round intro): try later
            if info.traits and (not self.kn.traits(info.name) or set(info.traits) != set(self.kn.traits(info.name))):
                self.kn.learn(info.name, traits=info.traits)
            star = star_from_price(self.kn, info.name, info.sell) if info.sell else None
            star = star or star_from_bar(frame, b) or 1
            self.brain.units.append(Unit(info.name, star, b, is_bench(b), info.sell))
            new += 1
        if gone or new:
            self.log(f"  sync: -{len(gone)} +{new} -> {self.brain.summary()}")

    # --- shop ---
    def offers(self, frame):
        out = []
        for i in range(3):
            if shop_empty(frame, i):
                continue
            art = shop_art(frame, i)
            cost = shop_cost(frame, i)
            learned_cost = lambda n: self.kn.learned.get(n, {}).get("cost")
            # greyed out cards: art matches but the cost badge reads weird, trust the learned cost
            name, sc = self.shop.identify(art)
            if not name or sc < 0.85:
                name, sc = self.shop.identify(art, cost, learned_cost)
            if name and learned_cost(name):
                cost = learned_cost(name)
            lc = self.kn.learned.get(name, {}).get("cost") if name else None
            if name and cost is not None and lc is not None and lc != cost:
                name = None          # template disagrees with the cost badge: don't trust it
            if cost is None and name:
                cost = self.kn.cost(name)
            traits = tuple(self.kn.traits(name)) if name else ()
            if not name:
                t = identify_trait_icon(trait_icon(frame, i))
                traits = (t,) if t else ()
            owned = bool(name) and any(u.name == name and u.star == 1 for u in self.brain.units)
            out.append(Offer(i, name, cost, bool(merge_arrow(frame, i)) or owned, traits))
        return out

    def sell(self, u: Unit, force: bool = False, allow_perm: bool = False) -> bool:
        if not u.bar:
            return False
        info, f = self.inspect(u.bar)
        if not info:
            self.close_panel()
            return False
        if not info.name and u.name in ("?", None):
            self.close_panel()            # can't tell what it is, never sell blind
            self.log("  keep unreadable unit (won't sell blind)")
            return False
        wrong = u.name not in ("?", None) and info.name and info.name != u.name
        spare = not wrong and self.maxed(info.name) and u.star < 3
        if allow_perm and not wrong and info.name and info.name != "Golden Knight":
            spare = True                       # funding Golden Knight: a bench comp troop may go
        if info.name and comp.is_perm(info.name, self.team_size_cached) and not spare and \
                (wrong or not (force and any(x is not u and x.name == info.name for x in self.brain.units))):
            self.close_panel()
            star = star_from_price(self.kn, info.name, info.sell)
            if u in self.brain.units:
                self.brain.units.remove(u)
            self.brain.units.append(Unit(info.name, star, u.bar, is_bench(u.bar), info.sell))
            self.log(f"  keep {info.name} ({star}*) - permanent troop" + (f" (expected {u.name}: positions were stale)" if wrong else ""))
            return False
        sell = find_exact(info.raw and [(t, c, 1.0) for t, c in info.raw], "sell")
        if not sell:
            self.close_panel()
            return False
        self.s.tap(*sell)
        self.bench_blocked = False
        time.sleep(0.4)
        self.log(f"SELL {info.name or u.name} ({u.star}*) +{info.sell}")
        if u in self.brain.units:
            self.brain.units.remove(u)
        return True

    def buy(self, frame, o: Offer, deploy: bool, identify: bool = True):
        before = blue_bars(frame)
        art = shop_art(frame, o.slot)
        icon = trait_icon(frame, o.slot)
        self.s.tap(SHOP_X[o.slot], SHOP_Y)
        if getattr(self, "last_elixir", None) is not None:
            self.last_elixir = max(self.last_elixir - (o.cost or 0), 0)
        new = []
        for wait in (0.6, 0.5):
            time.sleep(wait)
            f = self.s.grab()
            after = blue_bars(f)
            new = [b for b in after if all((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 > 0.03 ** 2 for a in before)]
            # in battle field units walk around, only trust the bench
            if not deploy or any(is_bench(b) for b in new):
                new = [b for b in new if is_bench(b)]
            if new or o.merges:
                break
        if not new and not o.merges:
            # nothing showed up (bench full / no elixir / missed it), pause buying for a bit
            self.blocked_until = time.time() + 4
            if sum(1 for b in blue_bars(f) if is_bench(b)) >= 5:
                self.bench_blocked = True
        name = o.name
        self.last_new = new[0] if new else None
        if new and identify and not o.name:
            # figure out what we just bought + teach the shop reader its art
            b = new[0]
            info, _ = self.inspect(b)
            self.close_panel()
            if info and info.name:
                if info.traits:
                    self.kn.learn(info.name, traits=info.traits, cost=o.cost)
                    if len(info.traits) == 1:
                        save_trait_icon(info.traits[0], icon)
                if name != info.name:
                    self.shop.save(info.name, art)
                name = info.name
        elif new and o.name:
            pass
        if name is None:
            self.shop.save_unknown(art)
            self.log(f"BUY slot{o.slot} (unknown, cost {o.cost})")
            return f
        self.brain.on_bought(name)
        nu = [u for u in self.brain.units if u.name == name and u.bar is None]
        if new and nu:
            nu[0].bar, nu[0].bench = new[0], is_bench(new[0])
        self.log(f"BUY {name} ({o.cost}){' MERGE' if o.merges else ''} -> {self.brain.summary()}")
        return f

    def bench_units(self, frame):
        out = []
        for b in blue_bars(frame):
            if not is_bench(b):
                continue
            u = next((u for u in self.brain.units if u.bar and abs(u.bar[0] - b[0]) < 0.04
                      and abs(u.bar[1] - b[1]) < 0.04), None)
            out.append(u or Unit("?", 1, b, True))
        return out

    def shop_step(self, frame, hud, deploy: bool) -> bool:
        if hud.elixir is not None:
            self.last_elixir = hud.elixir
            self.miss_elixir = 0
        else:
            self.miss_elixir = getattr(self, "miss_elixir", 0) + 1
        # can't read elixir: use the last read, game just refuses if we're short
        E = hud.elixir if hud.elixir is not None else getattr(self, "last_elixir", None)
        if E is None or (hud.elixir is None and self.miss_elixir > 3):
            E = 5
        frame = self.settled(frame)
        offers = self.offers(frame)
        bench = self.bench_units(frame)
        if self.round != getattr(self, "_blk_round", None):
            self._blk_round, self.bench_blocked = self.round, False
        bench_free = 0 if (hud.bench_full or getattr(self, "bench_blocked", False)
                           or time.time() < getattr(self, "blocked_until", 0)) else 5 - len(bench)
        field_n, team = self.field_count(frame, hud)
        room = bench_free + (max(team - field_n, 0) if deploy else 0)
        rnd = self.round or 1
        afford = [o for o in offers if o.cost is not None and o.cost <= E]
        # already 3 star = done, never buy more copies (my rule)
        afford = [o for o in afford if not self.maxed(o.name)]
        offers = [o for o in offers if not self.maxed(o.name)]
        perm = lambda o: bool(o.name) and comp.is_perm(o.name, team)

        def go(o, why):
            self.log(f"  -> {why}")
            self.buy(frame, o, deploy)
            return True

        # 1) perm merge. unknown card w/ a merge arrow is a copy of something we own
        for o in sorted(afford, key=lambda o: (not perm(o), -o.cost)):
            if o.merges and (perm(o) or not o.name):
                return go(o, f"1 perm merge {o.name or 'slot%d' % o.slot}")
        # never sell something the shop can merge right now, merge first
        self.merge_names = {o.name for o in offers if o.merges and o.name}
        # my rule: no temps while a needed card is showing
        # perm merge > gk > comp troop > any merge, then goblins / fillers / cycling

        def make_room(why, field=True):
            if not deploy:
                return False                   # sell-to-afford only in deploy
            junk = self.bench_junk(bench, deploy, force=True)
            if junk and self.sell(junk[0]):
                self.log(f"  (sold {junk[0].name} {why})")
                return True
            if field and deploy and self.sell_field_temp(frame, hud, team):
                self.log(f"  (sold a field temp {why})")
                return True
            return False

        def wait(o, why):
            key = (self.round, why, o.slot)
            if getattr(self, "_hold_logged", None) != key:
                self._hold_logged = key
                self.log(f"  hold: {why} {o.name or 'slot%d' % o.slot} ({o.cost}, have {E})")
            return False

        # a) gk showing: buy it, or sell to afford / make room, else wait
        gk = next((o for o in offers if o.name == "Golden Knight"), None)
        if gk and gk.cost is not None:
            if gk.cost <= E:
                if room > 0 or gk.merges or self.first_try(gk):
                    return go(gk, "Golden Knight")
                return True if make_room("for Golden Knight") else wait(gk, "no room for")
            # sell a bench comp troop (it's not playing anyway) to afford gk / its merge
            return True if make_room(f"to afford Golden Knight ({gk.cost}, have {E})") or \
                (deploy and self.sell_bench_comp(f"to afford Golden Knight ({gk.cost}, have {E})", bench, team, gk)) else wait(gk, "saving for")
        # b) affordable comp troop (biggest first)
        ps = sorted([o for o in afford if perm(o)], key=lambda o: -comp.PERMANENT.get(o.name, 3))
        if ps:
            if room > 0 or ps[0].merges or self.first_try(ps[0]):
                return go(ps[0], f"4 perm {ps[0].name}")
            return True if make_room(f"for {ps[0].name}") else wait(ps[0], "no room for")
        # c) any affordable merge
        ms = sorted([o for o in afford if o.merges], key=lambda o: o.cost)
        if ms:
            return go(ms[0], f"3 merge {ms[0].name or 'slot%d' % ms[0].slot}")
        # d) can't afford what we want: sell junk or wait, any buy refreshes it away
        need = sorted([o for o in offers if (perm(o) or o.merges) and o.cost is not None and o.cost > E],
                      key=lambda o: (not perm(o), -comp.PERMANENT.get(o.name, 0)))
        if need:
            o = need[0]
            helps_now = o.merges or (perm(o) and (field_n < team or self.weaker_on_field(o, team)))
            return True if make_room(f"to afford {o.name} ({o.cost}, have {E})", field=perm(o)) or \
                (deploy and helps_now and self.sell_bench_comp(f"to afford {o.name} ({o.cost}, have {E})", bench, team, o)) \
                else wait(o, "saving for")
        # 2) spear goblins, sell later for bonus elixir
        for o in afford:
            if o.name == "Spear Goblin" and room > 0 and rnd <= 6:
                return go(o, "2 spear goblin")
        # early: fill every slot, comp troops first then knight / goblins / firecracker
        if deploy and (rnd <= 2 or field_n + len(bench) < team) and room > 0:
            early = [o for o in afford if o.name in comp.EARLY_GOOD] or \
                    sorted(afford, key=lambda o: (o.cost, o.name is None))
            if rnd <= 2:                       # early: cheap units only (they pair into 2-stars)
                early = [o for o in early if (o.cost or 9) <= 3]
            if early and field_n + len(bench) < team:
                return go(early[0], f"fill board {early[0].name or 'slot%d' % early[0].slot}")
        # sell bench junk: spear goblins, merged 2* temps, extra temps
        junk = self.bench_junk(bench, deploy)
        if junk and self.sell(junk[0]):
            return True
        # 5) cheap troop to refresh, only w/ spare elixir. keep 4-6 spare while winning
        winning = self.hp_drop == 0 and rnd >= 3
        # only bank once the whole comp's in and 2*+, till then keep cycling
        done = all(any(u.name == n and u.star >= 2 for u in self.brain.units) for n in comp.PERMANENT)
        # cycling burns elixir, keep enough for a comp copy
        # keep 5 (a gk) but past that keep rolling, sitting on 16 elixir does nothing
        reserve = 5
        cyc = {}                               # no per round cap
        # a cycle nets ~1 elixir so it just needs the card affordable + a gk left after
        # kinda messy, probably come back to this
        fodder = [o for o in afford if not perm(o) and not o.merges and o.cost <= E]
        if any(not o.name and (o.cost or 0) >= 4 for o in offers):
            fodder = []                        # an unreadable 4-5 cost card may be Golden Knight: don't roll it away
        if fodder and bench_free > 0 and cyc.get(self.round, 0) < 2 and (not deploy or (hud.time_left or 0) > 6):
            cyc[self.round] = cyc.get(self.round, 0) + 1
            self.cycles = cyc
            self.log(f"  shop before cycle: {[(x.name, x.cost, x.merges) for x in offers]}")
            o = min(fodder, key=lambda o: (o.name != "Spear Goblin", o.cost))
            self.buy(frame, o, deploy)
            if self.last_new:
                u = next((u for u in self.brain.units if u.bar == self.last_new), None)
                if not (u and comp.is_perm(u.name, team)):
                    self.sell(u or Unit(o.name or "?", 1, self.last_new, True))
            self.log(f"  -> 5 cycle via {o.name or 'slot%d' % o.slot} (E={E}, reserve={reserve})")
            return True
        # 6) nothing useful, save it
        return False

    @staticmethod
    def hex_of(bar):
        # snap to the hex, dropping on the body grabbed the wrong unit sometimes
        if bar is None or is_bench(bar):
            return unit_point(bar)
        x, y = bar[0] - 0.015, bar[1] + 0.04
        h = min(comp.ALL_HEXES, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
        if (h[0] - x) ** 2 + (h[1] - y) ** 2 < 0.05 ** 2:
            return h
        return x, y

    def first_try(self, o) -> bool:
        # bench looks full but we can afford it, try once before selling
        key = (self.round, o.name, o.slot)
        tried = getattr(self, "tried_buys", set())
        if key in tried:
            return False
        tried.add(key)
        self.tried_buys = tried
        return True

    def weaker_on_field(self, o, team) -> bool:
        v = comp.keep_value(o.name, 1, team)
        return any(comp.keep_value(u.name, u.star, team) < v for u in self.brain.units if not u.bench and u.bar)

    def sell_bench_comp(self, why, bench, team, target=None) -> bool:
        # never gk, never what we're buying
        field = [u.name for u in self.brain.units if not u.bench]
        cap = comp.keep_value(target.name, 2 if target.merges else 1, team) if target is not None and target.name else 99
        cands = [u for u in bench if u.name not in ("?", None, "Golden Knight") and comp.is_perm(u.name, team)
                 and not (target is not None and u.name == target.name)
                 and comp.keep_value(u.name, u.star, team) < cap]
        if not cands:
            return False
        u = min(cands, key=lambda u: (u.name not in field, comp.keep_value(u.name, u.star, team)))
        if self.sell(u, force=True, allow_perm=True):
            self.log(f"  (sold bench {u.name} {u.star}* {why})")
            return True
        return False

    def bench_junk(self, bench, deploy, force=False):
        team = self.team_size_cached
        rnd = self.round or 1
        out = []
        keep = getattr(self, "merge_names", set())
        for u in bench:
            if self.maxed(u.name) and u.star < 3:
                out.append((0, u))                     # spare copy of a finished 3-star troop
                continue
            if comp.is_perm(u.name, team) or u.name in keep:
                continue
            econ = u.name in comp.ECONOMY
            if u.name == "Spear Goblin":
                out.append((0, u))                     # sells for bonus Elixir
            elif u.star >= 2:
                out.append((1, u))                     # temp merge done: cash it in
            elif rnd >= 3 and not (econ and rnd <= 4):
                out.append((2, u))                     # off-comp troop: make room for the comp
            elif force or not deploy and rnd >= 3 or len(bench) >= 4:
                out.append((3, u))
        return [u for _, u in sorted(out, key=lambda z: z[0])]

    def sell_field_temp(self, frame, hud, team) -> bool:
        if (self.round or 1) < 3:
            return False
        keep = getattr(self, "merge_names", set())
        field = [u for u in self.brain.units if u.bar and not u.bench and not comp.is_perm(u.name, team)
                 and u.name not in keep]
        if (self.round or 1) <= 4:
            field = [u for u in field if u.name not in comp.ECONOMY] or field
        if not field:
            return False
        w = min(field, key=lambda u: comp.keep_value(u.name, u.star, team))
        return self.sell(w)

    def field_count(self, frame, hud):
        team = self.team_size(hud)
        if hud.board:
            return hud.board[0], hud.board[1]
        return sum(1 for b in blue_bars(frame) if not is_bench(b)), team

    def fill_field(self, frame, hud) -> bool:
        if not hud.board or getattr(self, "field_full_round", None) == self.round:
            return False                       # no "x/y" label read: don't guess, don't drag
        field_n, team = hud.board
        if field_n >= team:
            return False
        bench = self.bench_units(frame)
        if not bench:
            return False
        tries = getattr(self, "fill_tries", {})
        if tries.get(self.round, 0) >= 3:
            self.field_full_round = self.round
            return False
        u = max(bench, key=lambda u: comp.keep_value(u.name, u.star, team))
        on_field = [unit_point(b) for b in blue_bars(frame) if not is_bench(b)]
        tgt = self.free_spot(u.name, on_field)
        self.hold_drag(self.hex_of(u.bar), tgt)
        self.log(f"  field <- {u.name} {u.star}* ({field_n}/{team})")
        time.sleep(0.4)
        h2 = read_hud(self.s.grab(), self.me)
        if h2.board and h2.board[0] <= field_n:
            tries[self.round] = tries.get(self.round, 0) + 1
            self.fill_tries = tries
            self.bad_spots = {self.round: getattr(self, "bad_spots", {}).get(self.round, []) + [tgt]}
            self.log(f"  (drag didn't add a unit: board still {h2.board}; avoiding {tgt[0]:.2f},{tgt[1]:.2f})")
            if h2.board[0] >= h2.board[1]:
                self.field_full_round = self.round
            return True
        self.land(u, tgt)
        return True

    def free_spot(self, name, taken):
        # stay clear of feet + hexes that already failed
        bad = getattr(self, "bad_spots", {}).get(self.round, [])
        feet = [(t[0], t[1] + 0.03) for t in taken]

        def free(p):
            if any(abs(p[0] - b[0]) < 0.03 and abs(p[1] - b[1]) < 0.02 for b in bad):
                return False
            return all(abs(p[0] - t[0]) > 0.075 or abs(p[1] - t[1]) > 0.045 for t in feet)
        if name in comp.FORMATION and free(comp.spot(comp.FORMATION[name])):
            return comp.spot(comp.FORMATION[name])
        goblin = name in ("Goblins", "Spear Goblin")
        melee = name != "?" and self.kn.melee(name) and not goblin
        order = comp.FILLER_MELEE if melee else comp.FILLER_RANGED
        allspots = comp.ALL_HEXES
        for cr in list(order) + allspots:
            if free(comp.spot(cr)):
                return comp.spot(cr)
        return comp.HEXES[3][0]

    def take_orbs(self, frame) -> bool:
        now = time.time()
        self.orb_t = {k: t for k, t in getattr(self, "orb_t", {}).items() if now - t < 4}
        orbs = [o for o in find_orbs(frame) + find_gold_orbs(frame) if (round(o[0], 1), round(o[1], 1)) not in self.orb_t]
        # orb still there after 3 taps isn't tappable yet, skip it this round
        tries = getattr(self, "orb_tries", {})
        orbs = [o for o in orbs if tries.get((self.round, round(o[0], 1), round(o[1], 1)), 0) < 3]
        for o in orbs:
            k = (self.round, round(o[0], 1), round(o[1], 1))
            tries[k] = tries.get(k, 0) + 1
            self.orb_tries = tries
            self.orb_t[(round(o[0], 1), round(o[1], 1))] = now
            self.s.tap(*o)
            time.sleep(0.6)
            f = self.s.grab()
            items = read_text(f)
            self.log(f"  ORB tapped at ({o[0]:.2f},{o[1]:.2f}): {[t for t, _, _ in items][:14]}")
            self.log.snap(f, "orb")
            self.items_pending = min(getattr(self, "items_pending", 0) + 1, 2)
            self.pick_reward(items)
        return bool(orbs)

    def pick_reward(self, items) -> bool:
        best = None
        if any("not enough" in t.lower() for t, _, _ in items):
            return False                       # the 'Not enough elixir!' toast, not a reward choice
        for t, c, _ in items:
            sc, label = comp.reward_score(t)
            if sc and 0.25 < c[1] < 0.85 and (best is None or sc > best[0]):
                best = (sc, label, c, t)
        if not best:
            return False
        self.s.tap(*best[2])
        time.sleep(0.6)
        self.log(f"  REWARD picked: {best[1]} ('{best[3]}')")
        f = self.s.grab()
        it = read_text(f)
        for w in ("select", "choose", "claim", "ok", "confirm"):
            p = find_exact(it, w)
            if p:
                self.s.tap(*p)
                break
        self.log.snap(f, "reward")
        return True

    REWARD_WORDS = ("steady income", "new recruit", "gain +", "for the next", "unlock it", "random 1-star",
                    "copy of this", "equipped troop", "emblem")

    def reward_popup(self, hud) -> bool:
        # elixir first, else the mystery troop
        low = " ".join(t.lower() for t, _, _ in hud.texts)
        if any(w in low for w in self.REWARD_WORDS):
            self.log.snap(self.s.grab(), "reward_popup")
            # score each title by its whole block (title + description)
            items = []
            for t, c, conf in hud.texts:
                block = " ".join(x.lower() for x, cc, _ in hud.texts
                                 if abs(cc[1] - c[1]) < 0.06 and cc[1] >= c[1] - 0.005)
                items.append((block, c, conf))
            if self.pick_reward(items):
                self.badge_claimed, self.badge_tries = getattr(self, "badge_claimed", 0) + 1, 0
                return True
        # ruler badge above our hp, ocr barely reads it so just tap it once a round
        # rewards at 3, 6, 9 hp lost
        lost = 10 - hud.hp if (hud.hp and 0 < hud.hp < 10 and (self.round or 1) >= 2) else 0
        due = min(lost // 3, 3)
        claimed = getattr(self, "badge_claimed", 0)
        if hud.phase == "deploy" and due > claimed and not hud.panel_open \
                and time.time() - getattr(self, "badge_t", 0) > 2.5:
            self.badge_t = time.time()
            self.badge_tries = getattr(self, "badge_tries", 0) + 1
            if self.badge_tries >= 2:          # a tap that opened nothing still counts after 2 tries
                self.badge_claimed, self.badge_tries = claimed + 1, 0
            self.s.tap(*BADGE_XY)
            self.log(f"  ruler badge tapped (lost {lost} hp, milestone {claimed + 1}/{due})")
            time.sleep(0.6)
            f = self.s.grab()
            self.log.snap(f, "badge_tap")
            texts = read_text(f)
            if any(w in " ".join(t.lower() for t, _, _ in texts) for w in self.REWARD_WORDS):
                items = [(" ".join(x.lower() for x, cc, _ in texts if abs(cc[1] - c[1]) < 0.06 and cc[1] >= c[1] - 0.005), c, conf)
                         for t, c, conf in texts]
                self.pick_reward(items)
                self.badge_claimed, self.badge_tries = claimed + 1, 0   # popup opened: milestone done
            return True
        # ruler quest badge n/m on the right: full -> tap to claim
        for t, (x, y) in [(t, c) for t, c, _ in hud.texts]:
            m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", t)
            if not (m and x > 0.85 and 0.60 < y < 0.72 and int(m.group(2)) > 0):
                continue
            full = int(m.group(1)) >= int(m.group(2))
            # badge gives a reward after the king drops hp even if not full
            hurt = (self.hp_drop or 0) > 0 and getattr(self, "badge_round", None) != self.round
            if (full or hurt) and time.time() - getattr(self, "badge_t", 0) > 5:
                self.badge_t = time.time()
                self.badge_round = self.round
                self.s.tap(x, y - 0.02)
                self.log(f"  ruler badge {t} tapped ({'full' if full else f'lost {self.hp_drop} hp'})")
                time.sleep(0.5)
                self.log.snap(self.s.grab(), "badge_tap")
                return True
        return False

    def team_size(self, hud):
        t = hud.board[1] if hud.board else min((self.round or 1) + 1, 6)
        self.team_size_cached = t
        return t

    # --- field ---
    rearranged = None
    _replan = 0
    promotions: dict = {}

    def bench_beats_field(self, hud):
        team = self.team_size(hud)
        field = [u for u in self.brain.units if not u.bench and u.bar]
        bench = [u for u in self.brain.units if u.bench and u.bar and comp.is_perm(u.name, team)]
        names = [u.name for u in field]
        for b in bench:
            if b.name in names:
                continue                       # its copy already plays
            if (hud.board[0] if hud.board else len(field)) < team:
                return True
            if any((not comp.is_perm(x.name, team) and x.name != "?") or names.count(x.name) > 1 for x in field):
                return True
            # worth more than something on the field (gk sat on the bench all R3 once)
            weakest = min((comp.keep_value(x.name, x.star, team) for x in field), default=0)
            if comp.keep_value(b.name, b.star, team) > weakest + 0.05:
                return True
        return False

    def arrange(self, hud):
        team = self.team_size(hud)
        self.sync(self.s.grab(), deploy=True)
        # dupes are where ghost entries hide, check each copy first
        bars = blue_bars(self.s.grab())
        names = [u.name for u in self.brain.units if u.bar]
        for u in [u for u in list(self.brain.units) if u.bar and names.count(u.name) > 1][:4]:
            if (hud.time_left or 0) >= 6 and time.time() - getattr(u, "vt", 0) > 5:
                self.verify_unit(u, bars)
        units = [u for u in self.brain.units if u.bar]
        # a second copy adds no trait, a missing comp troop gets the slot
        ranked = sorted(units, key=lambda u: -comp.keep_value(u.name, u.star, team))
        plan, seen = [], set()
        for u in ranked:
            if u.name not in seen or u.name == "?":
                plan.append(u)
                seen.add(u.name)
        plan = (plan + [u for u in ranked if u not in plan])[:team]
        on_field = [u for u in units if not u.bench]
        field_now = max(hud.board[0] if hud.board else 0, len(on_field))
        # swap planned bench unit in. dupe comp troop goes to bench, temps get sold
        for u in [u for u in plan if u.bench]:
            if any(x.name == u.name and x.star >= u.star for x in on_field):
                continue                       # an equal/better copy already plays: nothing to gain
            # comp troop that didn't make the plan: drag the bench troop onto it = swap
            dup = [x for x in on_field if x not in plan and comp.is_perm(x.name, team) and x.name != u.name]
            if field_now >= team and dup and (hud.time_left or 0) >= 3 and u.bar:
                w = min(dup, key=lambda x: comp.keep_value(x.name, x.star, team))
                # double check both first, a bad list once swapped gk off the field
                if (hud.time_left or 0) >= 6 and (self.verify_unit(u) or self.verify_unit(w)):
                    self.log("  swap plan was built on a wrong label: re-planning")
                    if self._replan < 2:
                        self._replan += 1
                        return self.arrange(hud)
                    return None
                before = self.crop_at(self.s.grab(), unit_point(u.bar))
                self.hold_drag(unit_point(u.bar), self.hex_of(w.bar))
                time.sleep(0.3)
                if not self.changed(before, self.crop_at(self.s.grab(), unit_point(u.bar))):
                    # bench slot didn't change, our idea of where the dupe stands was stale
                    self.log(f"  swap {u.name} failed (bench unchanged): re-identifying the field")
                    self.reidentify_field()
                    on_field[:] = [x for x in self.brain.units if not x.bench and x.bar]
                    dup = [x for x in on_field if x not in plan and comp.is_perm(x.name, team) and x.name != u.name]
                    if not dup or (hud.time_left or 0) < 4:
                        continue
                    w = min(dup, key=lambda x: comp.keep_value(x.name, x.star, team))
                    self.hold_drag(unit_point(u.bar), self.hex_of(w.bar))
                self.log(f"  swap: {u.name} {u.star}* onto field, {w.name} {w.star}* to bench")
                old = u.bar
                u.bar, w.bar = w.bar, u.bar
                u.bench, w.bench = False, True
                self.land(u, unit_point(u.bar))
                w.bar = old
                if (hud.time_left or 0) >= 5:
                    self.verify_unit(w)            # the swapped-out troop should now be on the bench
                on_field.remove(w)
                on_field.append(u)
                continue
            out = [x for x in on_field if x not in plan and (not comp.is_perm(x.name, team) or
                                                              (self.maxed(x.name) and x.star < 3))
                   and x.name not in getattr(self, "merge_names", set())]
            if field_now >= team:
                if not out or (hud.time_left or 0) < 3:
                    continue
                w = min(out, key=lambda x: (x.name == "?", comp.keep_value(x.name, x.star, team)))
                if not self.sell(w, force=True):
                    continue
                on_field.remove(w)
                field_now -= 1
            tgt = self.free_spot(u.name, [unit_point(x.bar) for x in on_field])
            self.log(f"  field <- {u.name} {u.star}* (replacing a temp)")
            self.hold_drag(self.hex_of(u.bar), tgt)
            self.land(u, tgt)
            on_field.append(u)
            field_now += 1
        # formation: one drag each, only if it's clearly off
        placed = []
        for u in sorted(on_field, key=lambda u: -comp.PERMANENT.get(u.name, 0)):
            if (hud.time_left or 99) < 4 or u.name not in comp.FORMATION or not u.bar:
                continue
            tgt = comp.spot(comp.FORMATION[u.name])
            cur = unit_point(u.bar)
            if abs(cur[0] - tgt[0]) < 0.06 and abs(cur[1] - tgt[1]) < 0.035:
                placed.append(u.name)
                continue
            holder = next((x for x in on_field if x is not u and x.bar and x.name in placed and
                           abs(unit_point(x.bar)[0] - tgt[0]) < 0.06 and abs(unit_point(x.bar)[1] - tgt[1]) < 0.035), None)
            if holder:
                continue
            for attempt in range(2):
                # dropping on a taken hex swaps them, update the list or land() gets confused
                occ = next((x for x in on_field if x is not u and x.bar and
                            abs(unit_point(x.bar)[0] - tgt[0]) < 0.06 and abs(unit_point(x.bar)[1] - tgt[1]) < 0.035), None)
                old = u.bar
                self.hold_drag(self.hex_of(u.bar), tgt)
                if occ:
                    occ.bar = old
                self.land(u, tgt)
                ok = self.at_spot(u, tgt)
                self.log(f"  formation: {u.name} -> ({tgt[0]:.2f},{tgt[1]:.2f})" + ("" if ok else " MISSED"))
                if ok or (hud.time_left or 99) < 5:
                    break
                # we may have had the wrong unit: re-identify what's on the field, then retry
                self.sync(self.s.grab(), deploy=True)
                u = next((x for x in self.brain.units if x.name == u.name and not x.bench and x.bar), None)
                if not u:
                    break
            placed.append(u.name if u else "")
        # orb equipment goes to gk, else the best unit
        if equipment_waiting(self.s.grab()) and on_field and (hud.time_left or 0) >= 3:
            best = next((u for u in on_field if u.name == "Golden Knight"), None) or \
                max(on_field, key=lambda u: comp.keep_value(u.name, u.star, team))
            if best.bar:
                self.hold_drag(EQUIP_XY, self.hex_of(best.bar))
                self.log(f"  equipment -> {best.name}")
        f = self.s.grab()
        self.sync(f, deploy=True)
        self.log.snap(f, f"r{self.round}_arranged")
        self.log(f"  team: {self.brain.summary()}")

    # --- main ---
    def play_match(self, max_s=1500):
        t0 = time.time()
        idle = 0
        while time.time() - t0 < max_s:
            f = self.s.grab()
            hud = read_hud(f, self.me)
            low = [t.lower() for t, _, _ in hud.texts]
            if find_exact(hud.texts, "ok") and (find_text(hud.texts, "play again") or find_text(hud.texts, "victory")
                                                or find_text(hud.texts, "defeat")):
                res = "VICTORY" if find_text(hud.texts, "victory") else "DEFEAT" if find_text(hud.texts, "defeat") else \
                    ("1ST PLACE" if (self.hp or 0) > 0 else "?")
                self.log.snap(f, "result")
                place = placement(f, eliminated=False)
                self.log(f"=== RESULT: {res} place={place} (last hp {self.hp}, round {self.round}) ===")
                self.s.tap(*find_exact(hud.texts, "ok"))
                return True
            if find_exact(hud.texts, "leave") and find_exact(hud.texts, "spectate"):
                self.log.snap(f, "final")
                self.log(f"=== match over: place={placement(f, eliminated=True)} (round {self.round}) ===")
                self.s.tap(*find_exact(hud.texts, "leave"))
                return True
            if self.reward_popup(hud):
                continue
            if hud.phase == "?":
                idle += 1
                if idle % 10 == 0:
                    self.log(f"  (no phase) {low[:10]}")
                time.sleep(0.3)
                continue
            idle = 0
            if hud.round and hud.round != self.round:
                if hud.hp is not None and self.round_hp is not None:
                    self.hp_drop = max(self.round_hp - hud.hp, 0)
                self.round_hp = hud.hp
                self.round = hud.round
                self.log(f"===== ROUND {self.round} hp={hud.hp} elixir={hud.elixir} =====")
                self.log.snap(f, f"r{self.round}_start")
            if hud.hp is not None:
                self.hp = hud.hp
            deploy = hud.phase == "deploy"
            if hud.phase != self.last_phase:
                self.last_phase = hud.phase
                if deploy:
                    # start of deploy: tap everything for a fresh roster, ghosts pile up otherwise
                    # after that only new/unreadable units get tapped (full re-tap cost 5-12s)
                    t1 = time.time()
                    self.unread = {}
                    self.brain.units = [u for u in self.brain.units if u.name not in ("?", None)]
                    self.sync(self.s.grab(), deploy=True)
                    self.log(f"  roster ({time.time() - t1:.1f}s): {self.brain.summary()}")
            if hud.panel_open:
                self.close_panel(hud)
                continue
            self.close_tries = 0
            tl = hud.time_left if hud.time_left is not None else 99
            promote = deploy and tl >= 3 and self.promotions.get(self.round, 0) < 3 \
                and self.bench_beats_field(hud)
            if (deploy and 4 <= tl <= 16 and self.arranged_round != self.round) or promote:
                self._replan = 0
                if promote:
                    self.promotions[self.round] = self.promotions.get(self.round, 0) + 1
                    self.rearranged = self.round
                    self.log(f"  re-arrange: a comp troop on the bench beats a field unit (t={tl})")
                self.arranged_round = self.round
                self.arrange(hud)
                continue
            if self.take_orbs(f):
                continue
            if deploy and tl >= 2 and self.fill_field(f, hud):
                continue
            if deploy and tl >= 5 and time.time() - getattr(self, "verify_t", 0) > 3 and self.verify_one(hud, age=8):
                continue                       # keep the troop list true even while busy cycling
            acted = self.shop_step(f, hud, deploy)
            if not acted:
                # nothing to buy: re-check one troop (oldest first)
                if deploy and tl >= 5 and self.verify_one(hud):
                    continue
                time.sleep(0.2)
        return False

    def verify_one(self, hud, age=20) -> bool:
        now = time.time()
        cands = [u for u in self.brain.units if u.bar and now - getattr(u, "vt", 0) > age]
        if not cands:
            return False
        self.verify_t = now
        self.verify_unit(min(cands, key=lambda u: getattr(u, "vt", 0)))
        return True

    def verify_unit(self, u, bars=None) -> bool:
        u.vt = time.time()
        bars = bars if bars is not None else blue_bars(self.s.grab())
        if u not in self.brain.units:
            return False
        if not any(abs(b[0] - u.bar[0]) < 0.045 and abs(b[1] - u.bar[1]) < 0.045 for b in bars):
            self.brain.units.remove(u)
            self.log(f"  verify: {u.name} {u.star}* no longer there -> dropped")
            return True
        info, f2 = self.inspect(u.bar)
        self.close_panel()
        if not info or not info.name:
            return False
        star = star_from_price(self.kn, info.name, info.sell) if info.sell else u.star
        if info.name == u.name and star == u.star:
            return False
        self.log(f"  verify: {u.name} {u.star}* is really {info.name} {star}*")
        u.name, u.star, u.sell = info.name, star, info.sell
        for x in [x for x in self.brain.units if x is not u and x.bar and
                  abs(x.bar[0] - u.bar[0]) < 0.03 and abs(x.bar[1] - u.bar[1]) < 0.03]:
            self.brain.units.remove(x)         # same spot listed twice: ghost copy
        self.arranged_round = None             # the plan was built on a wrong list: arrange again
        return True


def to_battle(s: Screen, log, timeout=180) -> bool:
    t0 = time.time()
    pressed_at = 0
    while time.time() - t0 < timeout:
        f = s.grab()
        items = read_text(f)
        low = " ".join(t.lower() for t, _, _ in items)
        if "deploy phase" in low or "battle phase" in low or "round" in low and "time left" in low:
            return True
        battle = find_exact(items, "battle")
        lobby = "pass royale" in low or (battle and battle[1] > 0.6)
        if lobby:
            # main menu: hit Battle, never the Claim Reward bubble
            if time.time() - pressed_at > 20:
                s.tap(*(battle if battle and battle[1] > 0.6 else (0.5, 0.80)))
                pressed_at = time.time()
                log("[nav] pressed Battle")
            time.sleep(1.0)
            continue
        for word in ("leave", "ok", "continue", "claim"):   # end screens
            p = find_exact(items, word)
            if p:
                s.tap(*p)
                break
        else:
            if "tap" in low and "continue" in low:
                s.tap(0.5, 0.5)
        time.sleep(1.0)
    return False


def single_instance():
    # two bots on one phone fight each other
    import fcntl
    import sys
    lock = open(DATA / "bot.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another Merge Tactics bot is already running - stop it first (pkill -f clasher.mt.run).")
        sys.exit(1)
    return lock


def main():
    _lock = single_instance()  # noqa: F841 (held for the life of the process)
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--me", default="kayo")
    a = ap.parse_args()
    s = Screen()
    s.focus()
    for m in range(a.matches):
        log = Log()
        log(f"##### match {m + 1}/{a.matches}")
        if not to_battle(s, log):
            log("could not start a match")
            return
        Bot(s, log, a.me.lower()).play_match()
        time.sleep(3)


if __name__ == "__main__":
    main()
