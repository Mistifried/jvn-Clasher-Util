# remembers opponents between matches + scores how our answers went
# saves to data/learning.json

from __future__ import annotations

import json
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data" / "learning.json"
# bump when placement logic changes, old scores get tossed
LOGIC_VERSION = 3
EVAL_AFTER = 8.0


class Learner:
    def __init__(self, path: Path = PATH):
        self.path = path
        try:
            self.data = json.loads(path.read_text())
        except Exception:
            self.data = {}
        if self.data.get("logic_version") != LOGIC_VERSION:
            self.data["options"] = {}   # old scores, profiles stay
            self.data["hog"] = {}
            self.data["logic_version"] = LOGIC_VERSION
        self.data.setdefault("options", {})
        self.data.setdefault("opponents", {})
        self.data.setdefault("hog", {})
        self.pending: list[dict] = []
        self.opponent = "unknown"
        self.log = print

    # --- opponent profile ---
    def start_match(self, opponent: str, log=print):
        self.opponent = opponent or "unknown"
        self.log = log
        self.pending.clear()
        prof = self.profile()
        if prof["deck"]:
            log(f"[learn] known opponent '{self.opponent}': deck {prof['deck']} | "
                f"hog defenders {dict(sorted(prof['hog_defenders'].items(), key=lambda kv: -kv[1])[:3])}")

    def profile(self) -> dict:
        p = self.data["opponents"].setdefault(self.opponent, {})
        p.setdefault("deck", [])
        p.setdefault("plays", {})
        p.setdefault("lanes", {})
        p.setdefault("hog_defenders", {})
        p.setdefault("combos", {})
        p.setdefault("matches", 0)
        return p

    def deck_hint(self) -> list[str]:
        plays = self.profile()["plays"]
        ranked = sorted(plays, key=lambda c: -plays[c])
        return [c for c in ranked if plays[c] >= 2][:8] or ranked[:8]

    def set_opponent(self, name: str):
        if name and name != "unknown" and self.opponent == "unknown":
            self.opponent = name
            self.log(f"[learn] opponent identified: {name} | deck {self.deck_hint()}")

    def on_opp_play(self, card: str, lane: str, now: float, recent: list):
        p = self.profile()
        if card not in p["deck"]:
            p["deck"].append(card)
        p["plays"][card] = p["plays"].get(card, 0) + 1
        p["lanes"].setdefault(card, {"left": 0, "right": 0})[lane] += 1
        # combos: cards played within 6s of each other, same lane
        for q in recent:
            if q.card != card and now - q.t < 6 and (q.tx < 9) == (lane == "left"):
                key = "+".join(sorted([card, q.card]))
                p["combos"][key] = p["combos"].get(key, 0) + 1
        # hog defenders: whatever they drop within 4s of our hog, same lane
        for ev in self.pending:
            if ev["kind"] == "hog" and 0 <= now - ev["t"] <= 4.0 and ev["lane"] == lane:
                p["hog_defenders"][card] = p["hog_defenders"].get(card, 0) + 1

    def likely_hog_defenders(self, min_count: int = 2) -> list[str]:
        return [c for c, n in self.profile()["hog_defenders"].items() if n >= min_count]

    # --- scoring ---
    def record_defense(self, now, our_card, tag, enemy_card, target_ids, lane, my_tower_hp):
        self.pending.append({"kind": "def", "t": now, "card": our_card, "tag": tag, "enemy": enemy_card,
                             "ids": list(target_ids), "lane": lane, "hp0": my_tower_hp})

    def record_hog(self, now, lane, enemy_tower_hp):
        self.pending.append({"kind": "hog", "t": now, "lane": lane, "hp0": enemy_tower_hp})

    def tick(self, now: float, world, towers: dict):
        done = [ev for ev in self.pending if now - ev["t"] >= EVAL_AFTER]
        for ev in done:
            self.pending.remove(ev)
            if ev["kind"] == "def":
                alive = sum(1 for i in ev["ids"] if i in world.tracks and now - world.tracks[i].last_t < 1.0)
                killed = 1.0 - (alive / len(ev["ids"]) if ev["ids"] else 0.0)
                hp1 = towers.get(f"my_{ev['lane']}")
                hp0 = ev["hp0"]
                loss = (hp0 - (hp1 or 0)) if hp0 else 0.0
                score = max(-2.0, min(1.0, killed - max(0.0, loss) / 800.0))
                key = f"{ev['enemy']}|{ev['card']}|{ev['tag']}"
                self._update(self.data["options"], key, score)
                self.log(f"[learn] {key}: killed {killed:.0%}, tower -{max(0, loss):.0f} -> {score:+.2f} "
                         f"(avg {self.data['options'][key]['score']:+.2f} over {self.data['options'][key]['n']})")
            else:
                hp1 = towers.get(f"enemy_{ev['lane']}")
                dmg = (ev["hp0"] - (hp1 if hp1 is not None else 0)) if ev["hp0"] else 0.0
                score = max(-0.5, min(2.0, dmg / 600.0))
                key = f"{self.opponent}|{ev['lane']}"
                self._update(self.data["hog"], key, score)
                self.log(f"[learn] hog {ev['lane']}: {dmg:.0f} dmg -> {score:+.2f} "
                         f"(avg {self.data['hog'][key]['score']:+.2f} over {self.data['hog'][key]['n']})")

    @staticmethod
    def _update(table, key, score):
        e = table.setdefault(key, {"n": 0, "score": 0.0})
        e["n"] += 1
        e["score"] += (score - e["score"]) / min(e["n"], 10)

    # --- stuff the playbook asks ---
    def bad_option(self, enemy_card: str, our_card: str, tag: str) -> bool:
        # only skip it if it keeps failing AND something else did way better
        opts = self.data["options"]
        e = opts.get(f"{enemy_card}|{our_card}|{tag}")
        if not (e and e["n"] >= 3 and e["score"] < -0.3):
            return False
        for k, o in opts.items():
            en, card, _ = k.split("|", 2)
            if en == enemy_card and card != our_card and o["n"] >= 2 and o["score"] > e["score"] + 0.5:
                return True
        return False

    def hog_lane_score(self, lane: str) -> float | None:
        e = self.data["hog"].get(f"{self.opponent}|{lane}")
        return e["score"] if e and e["n"] >= 2 else None

    def end_match(self, result: str | None = None):
        p = self.profile()
        p["matches"] += 1
        if result:
            p.setdefault("results", []).append(result)
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True))


def tag_of(why: str) -> str:
    words = [w for w in why.replace(":", " ").split() if not w.startswith("[")][:3]
    return "-".join(words)
