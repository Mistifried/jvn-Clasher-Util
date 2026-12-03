# watch yourself play and log every card
# python3 -m clasher.observe, then start a match

from __future__ import annotations

import json
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2

from .detector import AsyncDetector
from .menus import classify
from .run import Logger, Player
from .screen import Screen
from .tracker import SPAWNERS
from .units import info

OUT = Path(__file__).resolve().parent.parent / "data" / "human"
# units that come with a card but aren't the card
CHILDREN = {"royal-guardian": "little-prince", "tesla-evolution-shock": "tesla"}
LANDS_ANYWHERE = {"miner", "goblin-barrel", "graveyard", "goblin-drill"}


class Observer(Player):
    def __init__(self, s, log, det, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(s, log, det, debug_dir=out / "frames", learner=None)
        self.out = out
        self.jsonl = open(out / "plays.jsonl", "a")
        self.seen: set[int] = set()        # friendly track ids already judged
        self.my_plays: list[dict] = []
        self.pending: list[dict] = []      # waiting ~1.5 s for the "after" screenshot
        self.elx_hist: deque = deque(maxlen=80)

    def situation(self, v) -> dict:
        w = self.world
        return {
            "t": round(v.t - self.match_start, 1), "timer": v.seconds_left, "phase": v.phase,
            "elixir_now": round(float(v.elixir), 1), "opp_elixir_est": round(float(w.opp_elixir or 0), 1),
            "towers": v.towers, "opp_last4": w.opp_recent_cards(4), "opp_hand_known": w.opp_hand_known(),
            "enemies": [{"name": t.name, "tx": round(float(t.tx), 1), "ty": round(float(t.ty), 1),
                         "hp": round(float(t.hp), 2), "vy": round(float(t.vy), 1)} for t in w.enemies(v.t)],
            "mine_on_field": [{"name": t.name, "tx": round(float(t.tx), 1), "ty": round(float(t.ty), 1)}
                              for t in w.mine(v.t)],
        }

    def elixir_before(self, t0: float) -> float:
        vals = [e for (t, e) in self.elx_hist if t0 - 2.0 <= t <= t0 + 0.2]
        return max(vals) if vals else 0.0

    def check_new_units(self, v, frame):
        now = v.t
        for t in list(self.world.tracks.values()):
            if t.enemy or t.id in self.seen:
                continue
            if now - t.first_t > 3.0:          # never confirmed in time: ignore for good
                self.seen.add(t.id)
                continue
            if t.hits < 2 or t.conf_sum / t.hits < 0.55:
                continue
            self.seen.add(t.id)
            u = info(t.name)
            if u.kind == "ui" or t.name in CHILDREN:
                continue
            card = u.card
            # spawned by one of our spawners nearby, not a play
            if any(not s.enemy and s.name in SPAWNERS and t.name in SPAWNERS[s.name]
                   and math.hypot(s.tx - t.tx, s.ty - t.ty) < 5 for s in self.world.tracks.values() if s.id != t.id):
                continue
            # troops/buildings only go on our side (or the pocket once a tower's down)
            if u.kind not in ("spell",) and card not in LANDS_ANYWHERE and t.first_ty < 14.5:
                continue
            # same card logged nearby recently, rest of the group or a re-detect
            if any(p["card"] == card and now - p["_t"] < 6.0 and
                   math.hypot(p["tile"][0] - t.tx, p["tile"][1] - t.ty) < 5.0 for p in self.my_plays):
                continue
            ev = {"n": len(self.my_plays) + 1, "card": card, "unit": t.name,
                  "tile": [round(float(t.tx), 1), round(float(t.first_ty), 1)],
                  "elixir_before": round(float(self.elixir_before(t.first_t)), 1), "cost": u.cost,
                  "_t": now, **self.situation(v)}
            self.my_plays.append(ev)
            cv2.imwrite(str(self.out / f"play{ev['n']:03d}_{card}.png"), frame)
            self.pending.append(ev)
            rec = {k: val for k, val in ev.items() if not k.startswith("_")}
            self.jsonl.write(json.dumps(rec) + "\n")
            self.jsonl.flush()
            foes = ", ".join(f"{e['name']}@({e['tx']:.0f},{e['ty']:.0f})" for e in rec["enemies"]) or "none"
            self.log(f"YOU PLAY {card:14s} @ ({rec['tile'][0]:4.1f},{rec['tile'][1]:4.1f}) "
                     f"elx {rec['elixir_before']:.1f} opp~{rec['opp_elixir_est']:.1f} timer {rec['timer']} | enemies: {foes}")

    def watch(self, max_seconds: float = 480) -> str:
        self.match_start = time.time()
        last_dump, blank_since = 0.0, None
        while time.time() - self.match_start < max_seconds:
            frame = self.s.grab()
            v = self.view(frame)
            self.elx_hist.append((v.t, float(v.elixir)))
            # battle's over: card bar gone + not a battle screen anymore
            if all(h is None for h in v.hand) and classify(frame) != "battle":
                blank_since = blank_since or time.time()
                if time.time() - blank_since > 3:
                    self.log(f"battle over. towers={self.towers} {self.world.summary()}")
                    cv2.imwrite(str(self.out / "end.png"), frame)
                    return "over"
            else:
                blank_since = None
            self.check_new_units(v, frame)
            for ev in list(self.pending):
                if v.t - ev["_t"] >= 1.5:
                    cv2.imwrite(str(self.out / f"play{ev['n']:03d}_{ev['card']}_after.png"), frame)
                    self.pending.remove(ev)
            if time.time() - last_dump > 0.5:
                last_dump = time.time()
                self.debug_dump(frame, v, None)
            time.sleep(0.05)
        return "timeout"


def main():
    s = Screen()
    det = AsyncDetector(s).start()
    out = OUT / f"session_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    log = Logger()
    log.f.close()
    log.path = out / "observe.log"
    log.f = open(log.path, "w")
    log(f"observer ready - start a match on your phone. Logging to {out}")
    n = 0
    while True:   # keep watching match after match until stopped
        while classify(s.grab()) != "battle":
            time.sleep(0.5)
        n += 1
        log(f"=== battle {n} detected - watching ===")
        obs = Observer(s, log, det, out / f"battle{n:02d}")
        obs.log_path_base = out / f"battle{n:02d}"
        obs.watch()
        log(f"battle {n} done. {len(obs.my_plays)} plays logged in {obs.out / 'plays.jsonl'}")
        time.sleep(3)


if __name__ == "__main__":
    main()
