# main loop for the hog bot
# python3 -m clasher.run --matches 3 [--debug]

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .battle import (CARD_DIR, FRAME_H, FRAME_W, CardReader, _ref, read_elixir, read_timer, read_tower_hp,
                     selected_slot, slot_tap, tile_to_norm)
from .deck import CARDS, Role
from .detector import AsyncDetector
from .menus import classify, start_training
from .playbook import Action, Hog26, View
from .screen import Screen
from .learner import Learner
from .ocr import read_text
from .tracker import World

LOG_DIR = Path(__file__).resolve().parent.parent / "data" / "logs"


class Logger:
    def __init__(self):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"match_{datetime.now():%Y%m%d_%H%M%S}.log"
        self.f = open(self.path, "w")
        self.t0 = time.time()

    def __call__(self, msg: str):
        line = f"[{time.time() - self.t0:6.1f}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def clamp_tile(card: str, tile):
    x, y = float(tile[0]), float(tile[1])
    x = min(max(x, 0.5), 17.5)
    if Role.SPELL in CARDS[card].roles:
        return x, min(max(y, 0.5), 31.5)
    return x, min(max(y, 17.5), 31.5)


class Player:
    def __init__(self, screen: Screen, log, det: AsyncDetector, debug_dir=None, learner: Learner | None = None,
                 deck: str = "hog26"):
        self.s = screen
        self.log = log
        self.det = det
        self.learn = learner
        if deck == "xbow":
            from .xbow import XBow
            self.reader = CardReader(card_dir=CARD_DIR / "xbow")
            self.brain = XBow(learner)
        else:
            self.reader = CardReader()
            self.brain = Hog26(learner)
        self.world = World()
        if learner:
            self.world.deck_hint = learner.deck_hint()
        self.plays = 0
        self.timer = None
        self.overtime = False
        self.towers = {}
        self.tower_state = {}
        self.last_hud = 0.0
        self.last_det_t = 0.0
        self.debug_dir = debug_dir
        self.match_start = time.time()
        self.det.tower_seen.clear()
        self.selected = None
        self.last_name_try = 0.0
        self.last_hand = [None] * 4
        self.sel_since = None
        self.last_deselect = 0.0

    # --- state ---
    def phase(self) -> str:
        s = self.timer
        if s is None:
            return "single"
        if self.overtime:
            return "triple" if s <= 60 else "double"
        return "double" if s <= 60 else "single"

    def view(self, frame) -> View:
        now = time.time()
        if now - self.last_hud > 1.5:
            self.last_hud = now
            t = read_timer(frame)
            if t is not None:
                if self.timer is not None and self.timer <= 5 and t >= 60:
                    self.overtime = True
                    self.log("== overtime ==")
                self.timer = t
            # alive/dead comes from the detector seeing the tower, ocr just gives the number
            seen = dict(self.det.tower_seen)
            for k in ("enemy_left", "enemy_right", "my_left", "my_right"):
                st = self.tower_state.setdefault(k, {"hp": 4424, "miss": 0, "dead": False})
                last = seen.get(k)
                if not st["dead"] and last is not None and now - self.match_start > 8 and now - last > 6.0:
                    st["dead"] = True
                    self.log(f"*** TOWER DESTROYED: {k} (detector hasn't seen it for 6 s) ***")
            raw = read_tower_hp(frame)
            for k, hp in raw.items():
                st = self.tower_state.setdefault(k, {"hp": 4424, "miss": 0, "dead": False})
                if st["dead"]:
                    continue
                if hp is not None and hp <= st["hp"] + 50:
                    now_t = time.time()
                    dt = max(now_t - st.get("t", now_t - 1.0), 0.5)
                    drop = st["hp"] - hp
                    # impossible drops are ocr errors (lost digit: 3912 -> 454)
                    if drop > 1200 * dt:
                        continue
                    # big drop needs a second read that agrees
                    if drop > 600:
                        pend = st.get("pending")
                        if pend is None or not (hp <= pend + 100 and pend - hp < 2000):
                            st["pending"] = hp
                            continue
                    st["hp"], st["miss"], st["pending"], st["t"] = hp, 0, None, now_t
                elif hp is None:
                    st["miss"] += 1
            self.towers = {k: (None if st["dead"] else st["hp"]) for k, st in self.tower_state.items()}
        elixir = read_elixir(frame)
        dets, dt = self.det.get()
        if dt > self.last_det_t:
            self.last_det_t = dt
            for p in self.world.update(dets, dt, self.phase(), elixir):
                self.log(f"  opp plays {p.card} ({p.cost}) at ({p.tx:.1f},{p.ty:.1f}) -> {self.world.summary()}")
                if self.learn:
                    self.learn.on_opp_play(p.card, "left" if p.tx < 9 else "right", dt, self.world.opp_plays[-6:-1])
        if self.learn:
            self.learn.tick(now, self.world, self.towers)
            if self.learn.opponent == "unknown" and now - self.match_start < 20 and now - self.last_name_try > 2:
                self.last_name_try = now
                self.learn.set_opponent(read_opponent_name(frame))
                if self.learn.opponent != "unknown":
                    self.world.deck_hint = self.learn.deck_hint()
        hand = self.reader.read_hand(frame, save_unknown=False)
        sel = selected_slot(frame)
        for i in range(4):  # a raised (selected) card isn't recognised - keep what was there
            if hand[i] is None and i == sel and self.last_hand[i]:
                hand[i] = self.last_hand[i]
        self.last_hand = hand
        return View(t=now, elixir=elixir, hand=hand,
                    seconds_left=self.timer, phase=self.phase(), towers=self.towers,
                    world=self.world, plays_made=self.plays)

    # --- acting ---
    def execute(self, a: Action, v: View) -> bool:
        if a.card not in v.hand:
            return False
        slot = v.hand.index(a.card) if a.card in v.hand else self.selected
        tile = clamp_tile(a.card, a.tile)
        if self.selected != slot:   # tapping an already-selected card would DESELECT it
            self.s.tap(*slot_tap(slot))
            time.sleep(0.06)
        self.s.tap(*tile_to_norm(*tile))
        time.sleep(0.3)
        after = self.reader.read_hand(self.s.grab(), save_unknown=False)
        if after[slot] == a.card:
            self.s.tap(*slot_tap(slot))  # didn't deploy - deselect so a later tap can't misfire
            self.log(f"  ! {a.card} did not deploy, deselected")
            return False
        self.plays += 1
        self.selected = None
        now = time.time()
        self.brain.mem.last_play_t = now
        self.world.note_my_play(now, a.card, tile)
        if hasattr(self.brain, "on_played"):
            self.brain.on_played(a, now)
        for tid in a.answers:
            tr = self.world.tracks.get(tid)
            if tr:
                tr.answered += 1
                tr.last_answer_t = now
        if self.learn and a.meta.get("kind") == "def":
            self.learn.record_defense(now, a.card, a.meta["tag"], a.meta["enemy"], a.answers, a.meta["lane"],
                                      self.towers.get(f"my_{a.meta['lane']}"))
        elif self.learn and a.meta.get("kind") == "hog":
            self.learn.record_hog(now, a.meta["lane"], self.towers.get(f"enemy_{a.meta['lane']}"))
        self.log(f"PLAY {a.card:<10} @ ({tile[0]:4.1f},{tile[1]:4.1f}) elx={v.elixir:4.1f} "
                 f"opp~{self.world.opp_elixir or 0:4.1f} {v.phase:<6} | {a.why}")
        return True

    def debug_dump(self, frame, v: View, a: Action | None) -> None:
        f = _ref(frame).copy()
        for t in self.world.tracks.values():
            if v.t - t.last_t > 0.6:
                continue
            x, y = tile_to_norm(t.tx, t.ty)
            px, py = int(x * FRAME_W), int(y * FRAME_H)
            col = (0, 0, 255) if t.enemy else (255, 160, 0)
            cv2.circle(f, (px, py), 6, col, -1)
            cv2.putText(f, f"{t.name}{'*' if t.answered else ''}", (px + 7, py), 0, 0.45, col, 2)
        if a:
            x, y = tile_to_norm(*clamp_tile(a.card, a.tile))
            cv2.circle(f, (int(x * FRAME_W), int(y * FRAME_H)), 14, (0, 255, 0), 3)
            cv2.putText(f, a.card, (int(x * FRAME_W) - 40, int(y * FRAME_H) - 18), 0, 0.6, (0, 255, 0), 2)
        cv2.putText(f, f"elx {v.elixir:.1f} opp~{self.world.opp_elixir or 0:.1f} t {v.seconds_left} {v.phase}",
                    (10, 1150), 0, 0.6, (255, 255, 255), 2)
        cv2.putText(f, "hand: " + " ".join(h or "?" for h in v.hand), (10, 1125), 0, 0.5, (255, 255, 255), 2)
        oh = self.world.opp_hand_known()
        cv2.putText(f, "opp hand: " + (" ".join(oh) if oh else "? (not all 8 known)") + f" | next: {self.world.opp_next_card()}",
                    (10, 1100), 0, 0.45, (80, 80, 255), 2)
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.debug_dir / f"{time.time() - self.match_start:06.1f}.jpg"), f)

    def play_match(self, max_seconds: float = 420) -> str:
        self.match_start = time.time()
        blank_since = None
        last_dump = 0.0
        last_sig, same_since = None, time.time()
        while time.time() - self.match_start < max_seconds:
            frame = self.s.grab()
            # frozen picture = mirroring paused/dc'd. refocus, give up after 60s
            sig = cv2.resize(frame, (32, 72)).astype(np.int16)
            if last_sig is not None and np.abs(sig - last_sig).mean() < 0.5:
                frozen = time.time() - same_since
                if frozen > 6 and int(frozen) % 10 == 7:
                    self.log(f"  ! screen frozen for {frozen:.0f}s - iPhone Mirroring paused/disconnected? refocusing")
                    self.s.focus()
                    time.sleep(1.0)
                if frozen > 60:
                    self.log("!!! iPhone Mirroring has been frozen for 60 s - stopping. Reconnect it and rerun.")
                    return "frozen"
            else:
                same_since = time.time()
            last_sig = sig
            v = self.view(frame)
            if all(h is None for h in v.hand):
                blank_since = blank_since or time.time()
                if time.time() - blank_since > 3 and classify(frame) != "battle":
                    self.log(f"battle over. towers={self.towers} {self.world.summary()}")
                    cv2.imwrite(str(self.log_path_base) + "_end.png", frame)
                    return "over"
                time.sleep(0.2)
                continue
            blank_since = None
            sel = selected_slot(frame)
            self.selected = sel
            if sel is None:
                self.sel_since = None
            else:
                self.sel_since = self.sel_since or time.time()
                # stray selection: one deselect tap if it sticks around, never loop it
                if time.time() - self.sel_since > 3.0 and time.time() - self.last_deselect > 3.0:
                    self.s.tap(*slot_tap(sel))
                    self.last_deselect = time.time()
                    self.log(f"  ! slot {sel} stayed selected, deselected once")
                    time.sleep(0.6)
                    continue
            a = self.brain.decide(v)
            if self.debug_dir and (a or time.time() - last_dump > 1.0):
                last_dump = time.time()
                self.debug_dump(frame, v, a)
            if a and self.execute(a, v):
                follow = a.then
                while follow:
                    time.sleep(0.12)
                    fv = self.view(self.s.grab())
                    if not self.execute(follow, fv):
                        break
                    follow = follow.then
            time.sleep(0.05)
        return "timeout"


def read_opponent_name(frame) -> str:
    f = _ref(frame)
    items = read_text(f[150:200, 50:330])
    names = [t for t, _, _ in items if len(t) >= 3]
    if not names:
        return "unknown"
    import unicodedata
    name = unicodedata.normalize("NFKD", max(names, key=len)).encode("ascii", "ignore").decode()
    return " ".join(name.lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--debug", action="store_true", help="save annotated frames every second")
    ap.add_argument("--deck", default="hog26", choices=["hog26", "xbow"])
    args = ap.parse_args()
    from .deck import use_deck
    use_deck(args.deck)
    s = Screen()
    det = AsyncDetector(s).start()
    if args.deck == "hog26":
        learner = Learner()
    else:
        # separate scores per deck, opponent profiles carry over
        from .learner import PATH
        lpath = PATH.with_name(f"learning_{args.deck}.json")
        learner = Learner(lpath)
        if not learner.data["opponents"]:
            learner.data["opponents"] = Learner().data["opponents"]
    for n in range(args.matches):
        log = Logger()
        log(f"=== match {n + 1}/{args.matches} ===")
        if not start_training(s, log=log):
            log("could not start a training match")
            return
        name = read_opponent_name(s.grab())
        learner.start_match(name, log)
        p = Player(s, log, det, debug_dir=log.path.with_suffix("") if args.debug else None, learner=learner,
                   deck=args.deck)
        p.log_path_base = log.path.with_suffix("")
        result = p.play_match()
        if result == "frozen":
            learner.save()
            return
        alive = {k: not st["dead"] for k, st in p.tower_state.items()}
        mine = sum(1 for k in ("enemy_left", "enemy_right") if not alive.get(k, True))
        theirs = sum(1 for k in ("my_left", "my_right") if not alive.get(k, True))
        learner.end_match(f"crowns {mine}-{theirs} (princess towers)")
        log(f"[learn] saved. opponent profile: {learner.profile()}")
        time.sleep(2)
    det.stop()


if __name__ == "__main__":
    main()
