# merge tactics screen reading (620x1404 mirroring frame, normalized)

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..ocr import read_text

DATA = Path(__file__).resolve().parents[2] / "data" / "mt"
CARD_DIR = DATA / "cards"      # <Troop Name>__<n>.png  shop-card art templates (self-labelled)
UNK_DIR = DATA / "unknown"
PANEL_DIR = DATA / "panels"     # unit panels whose name we could not read (review these)

SHOP_X = (0.287, 0.478, 0.667)
SHOP_Y = 0.925
ELIXIR_XY = (0.847, 0.951)
BENCH_Y = 0.80                  # unit feet on the bench row
FIELD_Y = (0.43, 0.77)          # our deploy hex field (bar y range)
BENCH_BAR_Y = 0.745             # bars below this are bench units


@dataclass
class Hud:
    phase: str = "?"            # deploy | battle | prepare | other
    round: int | None = None
    time_left: int | None = None
    elixir: int | None = None
    hp: int | None = None
    board: tuple[int, int] | None = None   # "3/5" label = on field / team size
    texts: list = field(default_factory=list)
    bench_full: bool = False
    panel_open: bool = False


def _digits(t):
    t = t.strip().strip("()[]{}|.,:;-_ ").replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    return int(t) if re.fullmatch(r"\d{1,2}", t) else None


def read_hud(frame, me: str = "kayo") -> Hud:
    items = read_text(frame)
    h = Hud(texts=items)
    low = [(t.lower(), c) for t, c, _ in items]
    for t, (x, y) in low:
        if y < 0.30 and ("deploy" in t or t.startswith(("depl", "depi", "dep1")) or "phase" in t and t.startswith("de")):
            h.phase = "deploy"
        elif y < 0.30 and ("battle" in t or t.startswith(("batt", "bat1", "bati")) or "phase" in t and t.startswith("ba")):
            h.phase = "battle"
        elif "prepare to battle" in t or "prepare" in t and y < 0.3:
            h.phase = "prepare"
        m = re.search(r"round\s*(\d+)", t)
        if m and y < 0.3:
            h.round = int(m.group(1))
        if "bench is full" in t:
            h.bench_full = True
    tl = next(((x, y) for t, (x, y) in low if "time left" in t), None)
    me_x = next((x for t, (x, y) in low if y < 0.22 and me in t), None)
    for t, (x, y) in low:
        d = _digits(t)
        if tl and d is not None and abs(y - tl[1] - 0.02) < 0.02 and abs(x - tl[0]) < 0.08:
            h.time_left = d
        if d is not None and y > 0.92 and x > 0.78:
            h.elixir = d
        m = re.search(r"(\d)\s*/\s*(\d)", t)
        if m and 0.40 < y < 0.50:
            h.board = (int(m.group(1)), int(m.group(2)))
    h.hp = read_hp(frame)
    if h.elixir is not None:
        learn_elixir_glyphs(frame, h.elixir)
    elif h.phase in ("deploy", "battle", "prepare"):
        h.elixir = read_elixir_fast(frame)
    h.panel_open = any(t.strip().lower() == "sell" for t, _, _ in items)
    return h


def read_hp(frame) -> int | None:
    hh, w = frame.shape[:2]
    row = frame[int(0.1815 * hh):int(0.1845 * hh)]
    hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
    blue = (cv2.inRange(hsv, (95, 50, 180), (112, 255, 255)).mean(axis=0) > 128)
    xs = np.where(blue)[0]
    if len(xs) < 3:
        return 0 if len(xs) == 0 and np.any(cv2.inRange(hsv, (0, 120, 120), (8, 255, 255))) else None
    col = int(xs[0] / (w / 4))
    x0, x1 = col * w / 4, (col + 1) * w / 4 - 0.035 * w   # bar ends before the number
    return int(round(10 * (xs[-1] - x0) / max(x1 - x0, 1)))


EDIGIT_DIR = DATA / "edigits"
_EDIG: list = []


def _blobs(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 185), (180, 90, 255))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    hh = crop.shape[0]
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bh > 0.3 * hh and a > 25 and bw < bh * 1.2:
            g = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8) * 255
            out.append((x, cv2.resize(g, (20, 28), interpolation=cv2.INTER_AREA).astype(np.float32)))
    return [g for _, g in sorted(out, key=lambda z: z[0])]


def _load_edigits():
    if _EDIG:
        return
    for p in list(DIGIT_DIR.glob("*.png")) + list(EDIGIT_DIR.glob("*.png")):
        bl = _blobs(cv2.imread(str(p)))
        if bl:
            _EDIG.append((int(p.stem.split("_")[0]), max(bl, key=lambda g: g.sum())))


def _classify_glyph(g):
    best, score = None, -1.0
    for d, t in _EDIG:
        sc = float(cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)[0, 0])
        if sc > score:
            best, score = d, sc
    return best if score > 0.6 else None


def elixir_crop(frame):
    h, w = frame.shape[:2]
    return frame[int(0.925 * h):int(0.975 * h), int(0.79 * w):int(0.905 * w)]


def read_elixir_glyphs(frame) -> int | None:
    _load_edigits()
    gl = _blobs(elixir_crop(frame))
    if not gl or len(gl) > 2:
        return None
    ds = [_classify_glyph(g) for g in gl]
    if any(d is None for d in ds):
        return None
    return int("".join(map(str, ds)))


def learn_elixir_glyphs(frame, value: int):
    _load_edigits()
    c = elixir_crop(frame)
    gl = _blobs(c)
    digits = str(value)
    if len(gl) != len(digits):
        return
    EDIGIT_DIR.mkdir(parents=True, exist_ok=True)
    have = {}
    for d, _ in _EDIG:
        have[d] = have.get(d, 0) + 1
    for d, g in zip(digits, gl):
        if have.get(int(d), 0) < 3:
            cv2.imwrite(str(EDIGIT_DIR / f"{d}_{int(time.time() * 1000)}.png"), cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR))
            _EDIG.append((int(d), g))
            have[int(d)] = have.get(int(d), 0) + 1


def read_elixir_fast(frame) -> int | None:
    g = read_elixir_glyphs(frame)
    if g is not None:
        return g
    h, w = frame.shape[:2]
    c = frame[int(0.925 * h):int(0.975 * h), int(0.79 * w):int(0.905 * w)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    m = 255 - cv2.inRange(hsv, (0, 0, 200), (180, 80, 255))
    bw = cv2.cvtColor(cv2.resize(cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255),
                                 None, fx=3, fy=3), cv2.COLOR_GRAY2BGR)
    for img in (bw, cv2.resize(c, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)):
        for t, _, _ in read_text(img):
            d = _digits(t)
            if d is not None:
                return d
    # vision skips lone digits so tile it twice (5 -> 55) and halve. hacky but works
    for t, _, _ in read_text(np.hstack([bw, bw])):
        t = t.replace(" ", "")
        if t.isdigit() and len(t) % 2 == 0 and t[: len(t) // 2] == t[len(t) // 2:]:
            return int(t[: len(t) // 2])
    return None


# --- trait icons on shop cards ---
ICON_DIR = DATA / "trait_icons"
_ICONS: dict = {}


def trait_icon(frame, i):
    h, w = frame.shape[:2]
    cx = SHOP_X[i]
    return frame[int(0.950 * h):int(0.975 * h), int((cx - 0.028) * w):int((cx + 0.028) * w)]


def _icon_prep(img):
    return cv2.cvtColor(cv2.resize(img, (32, 32)), cv2.COLOR_BGR2HSV).astype(np.float32)


def save_trait_icon(trait, icon):
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    have = _ICONS.setdefault(trait, [])
    if len(have) >= 4:
        return
    cv2.imwrite(str(ICON_DIR / f"{trait}__{int(time.time() * 1000)}.png"), icon)
    have.append(_icon_prep(icon))


def identify_trait_icon(icon):
    if not _ICONS and ICON_DIR.exists():
        for p in ICON_DIR.glob("*.png"):
            _ICONS.setdefault(p.stem.split("__")[0], []).append(_icon_prep(cv2.imread(str(p))))
    a = _icon_prep(icon)
    best, score = None, -1.0
    for t, ts in _ICONS.items():
        for x in ts:
            s = float(cv2.matchTemplate(a, x, cv2.TM_CCOEFF_NORMED)[0, 0])
            if s > score:
                best, score = t, s
    return best if score > 0.8 else None


# --- shop ---
def shop_art(frame, i):
    h, w = frame.shape[:2]
    cx = SHOP_X[i]
    return frame[int(0.897 * h):int(0.952 * h), int((cx - 0.062) * w):int((cx + 0.062) * w)]


DIGIT_DIR = DATA / "digits"
_DIGITS: list = []


def _digit_mask(crop):
    hh, ww = crop.shape[:2]
    crop = crop[int(0.28 * hh):int(0.78 * hh), int(0.22 * ww):int(0.66 * ww)]   # digit only
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 185), (180, 90, 255))
    return cv2.resize(m, (24, 28), interpolation=cv2.INTER_AREA).astype(np.float32)


def badge_crop(frame, i):
    h, w = frame.shape[:2]
    cx = SHOP_X[i] - 0.073
    return frame[int(0.876 * h):int(0.912 * h), int((cx - 0.032) * w):int((cx + 0.032) * w)]


def shop_cost(frame, i) -> int | None:
    # ocr can't read the fancy digits
    return _match_digit(badge_crop(frame, i))


def digit_at(frame, bx, by):
    h, w = frame.shape[:2]
    crop = frame[int((by - 0.018) * h):int((by + 0.018) * h), int((bx - 0.032) * w):int((bx + 0.032) * w)]
    return _match_digit(crop) if crop.size else None


def _match_digit(crop):
    if not _DIGITS:
        for p in DIGIT_DIR.glob("*.png"):
            _DIGITS.append((int(p.stem.split("_")[0]), _digit_mask(cv2.imread(str(p)))))
    m = _digit_mask(crop)
    best, score = None, -1.0
    for d, t in _DIGITS:
        s = float(cv2.matchTemplate(m, t, cv2.TM_CCOEFF_NORMED)[0, 0])
        if s > score:
            best, score = d, s
    return best if score > 0.55 else None


def merge_arrow(frame, i) -> bool:
    h, w = frame.shape[:2]
    cx = SHOP_X[i]
    # arrow tip pokes above the card's top edge (the art itself can be green)
    roi = frame[int(0.8825 * h):int(0.8885 * h), int((cx + 0.05) * w):int((cx + 0.085) * w)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (35, 100, 150), (90, 255, 255)).mean() / 255 > 0.15


def shop_empty(frame, i) -> bool:
    a = shop_art(frame, i)
    return float(a.std()) < 12


class ShopReader:
    # unknown art gets saved and labeled later

    def __init__(self):
        CARD_DIR.mkdir(parents=True, exist_ok=True)
        UNK_DIR.mkdir(parents=True, exist_ok=True)
        self.tpl: dict[str, list[np.ndarray]] = {}
        for p in CARD_DIR.glob("*.png"):
            self._add(p.stem.split("__")[0], cv2.imread(str(p)))

    @staticmethod
    def _prep(img):
        g = cv2.cvtColor(cv2.resize(img, (64, 56)), cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(g)

    def _add(self, name, img):
        self.tpl.setdefault(name, []).append(self._prep(img))

    def identify(self, art, cost=None, cost_of=None) -> tuple[str | None, float]:
        # knowing the cost narrows it a lot
        a = self._prep(art)
        core = a[5:51, 6:58]
        per = {}
        for name, ts in self.tpl.items():
            if cost is not None and cost_of is not None and cost_of(name) not in (cost, None):
                continue
            for t in ts:
                s1 = float(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)[0, 0])
                s2 = float(cv2.matchTemplate(t, core, cv2.TM_CCOEFF_NORMED).max())
                per[name] = max(per.get(name, -1.0), s1, s2)
        if not per:
            return None, -1.0
        ranked = sorted(per.items(), key=lambda kv: -kv[1])
        best, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if score >= 0.72 or (score >= 0.55 and score - second >= 0.15):
            return best, score
        return None, score

    def save(self, name, art):
        n = len(self.tpl.get(name, []))
        if n >= 3:
            return
        cv2.imwrite(str(CARD_DIR / f"{name}__{n}.png"), art)
        self._add(name, art)

    def save_unknown(self, art):
        cv2.imwrite(str(UNK_DIR / f"{int(time.time() * 1000)}.png"), art)


# --- our units ---
BENCH_SLOTS_X = (0.18, 0.305, 0.43, 0.555, 0.68)
BENCH_Y = 0.755                  # where a bench unit's bar would be (tap point = +0.035)
_BENCH_REF: list = []


def bench_slots(frame):
    # battle phase bench has no hp bars, compare to an empty bench
    if not _BENCH_REF:
        p = DATA / "bench_empty.png"
        _BENCH_REF.append(cv2.imread(str(p)).astype(np.int16) if p.exists() else None)
    ref = _BENCH_REF[0]
    h, w = frame.shape[:2]
    if ref is None or ref.shape[:2] != (h, w):
        return None
    y0, y1 = int(0.765 * h), int(0.835 * h)
    d = np.abs(frame[y0:y1].astype(np.int16) - ref[y0:y1]).sum(axis=2) > 60
    out = []
    for x in BENCH_SLOTS_X:
        if d[:, int((x - 0.045) * w):int((x + 0.045) * w)].mean() > 0.25:
            out.append(x)
    return out


def blue_bars(frame):
    bars = _field_and_bench_bars(frame)
    slots = bench_slots(frame)
    if slots is None:
        return bars
    field = [b for b in bars if not is_bench(b)]
    bench = [b for b in bars if is_bench(b)]
    for x in slots:
        if not any(abs(b[0] - x) < 0.05 for b in bench):
            bench.append((x, BENCH_Y))
    bench = [b for b in bench if any(abs(b[0] - x) < 0.05 for x in slots)]
    return sorted(field + bench, key=lambda p: (p[1], p[0]))


def _field_and_bench_bars(frame):
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (98, 130, 170), (110, 255, 255))
    m[: int(0.50 * h)] = 0
    m[int(0.86 * h):] = 0
    m[:, int(0.80 * w):] = 0          # our Ruler's bar on the right edge
    m[:, : int(0.08 * w)] = 0
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        bw, bh = st[i, 2], st[i, 3]
        if 22 < bw < 90 and 3 <= bh <= 16:
            out.append((round(cen[i][0] / w, 3), round(cen[i][1] / h, 3)))
    return sorted(out, key=lambda p: (p[1], p[0]))


def unit_point(bar):
    return bar[0], bar[1] + 0.035


def is_bench(bar):
    return bar[1] > BENCH_BAR_Y


@dataclass
class UnitInfo:
    name: str | None
    traits: list
    stars: int | None
    sell: int | None
    raw: list


def read_unit_panel(frame, kn) -> UnitInfo | None:
    items = read_text(frame)
    texts = [(t, c) for t, c, _ in items]
    sell = next((c for t, c in texts if t.strip().lower() == "sell"), None)
    if sell is None:
        return None
    tnames = {t.lower(): t for t in kn.trait_names()}
    name, traits = None, []
    # name = first panel text that matches a known troop
    for t, (x, y) in sorted(texts, key=lambda z: z[1][1]):
        if y > sell[1] or y < sell[1] - 0.45:
            continue
        tl = t.strip().lower()
        # S12 goblin is a troop and a trait, topmost match is the name
        if name is None and tl in tnames and kn.norm_exact(t):
            name = kn.norm_exact(t)
            continue
        if tl in tnames:
            traits.append(tnames[tl])
            continue
        if name is None and len(tl) > 3 and not any(ch.isdigit() for ch in tl):
            c = kn.canon(re.sub(r"^super\s+", "", t.strip(), flags=re.I))
            if c:
                name = c
    if name is None:
        PANEL_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(PANEL_DIR / f"{int(time.time() * 1000)}.png"), frame)
    price = digit_at(frame, sell[0] - 0.121, sell[1] - 0.016)
    return UnitInfo(name, traits, None, price, texts)


def find_orbs(frame):
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (39, 60, 212), (98, 132, 255))
    m[: int(0.40 * h)] = 0
    m[int(0.78 * h):] = 0
    m[:, : int(0.10 * w)] = 0
    m[:, int(0.88 * w):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        bw, bh, area = st[i, 2], st[i, 3], st[i, 4]
        if area > 700 and 0.5 < bw / max(bh, 1) < 1.8 and bw > 35:
            out.append((cen[i][0] / w, cen[i][1] / h))
    return out


def find_gold_orbs(frame):
    # dust clouds are the same color but ragged
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (15, 90, 200), (31, 200, 255))
    m[: int(0.40 * h)] = 0
    m[int(0.78 * h):] = 0
    m[:, : int(0.10 * w)] = 0
    m[:, int(0.88 * w):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        bw, bh, area = st[i, 2], st[i, 3], st[i, 4]
        if 2800 < area < 4200 and 0.75 < bw / max(bh, 1) < 1.33 and area / (bw * bh) >= 0.68:
            out.append((cen[i][0] / w, cen[i][1] / h))
    return out


EQUIP_SLOT = (0.252, 0.855)


def equipment_waiting(frame) -> bool:
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    r = hsv[int(0.825 * h):int(0.885 * h), int(0.19 * w):int(0.31 * w)]
    blue = ((r[..., 0] >= 95) & (r[..., 0] <= 125) & (r[..., 1] > 90) & (r[..., 2] > 150)).mean()
    return float(blue) > 0.06


def placement(frame, eliminated: bool):
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    best = None
    for cy in (0.24, 0.26, 0.28, 0.30, 0.32, 0.36, 0.40, 0.42, 0.44, 0.46, 0.48):
        r = hsv[int((cy - 0.03) * h):int((cy + 0.03) * h), int(0.42 * w):int(0.58 * w)].reshape(-1, 3)
        r = r[~((r[:, 0] >= 35) & (r[:, 0] <= 85) & (r[:, 1] > 80))]
        r = r[r[:, 2] > 150]
        if len(r) > 2000 and (best is None or len(r) > len(best)):
            best = r
    if best is None:
        return None
    hue = float(np.median(best[:, 0]))
    warm = hue < 35
    if eliminated:
        return 3 if warm else 4
    return 1 if warm else 2


def star_from_bar(frame, bar):
    # red 1, silver 2, gold 3
    if bar is None or is_bench(bar):
        return None
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yy, l = int(bar[1] * h), int(bar[0] * w)
    if not (9 <= yy < h - 9):
        return None
    while l > 30 and 90 <= hsv[yy, l - 1, 0] <= 125 and hsv[yy, l - 1, 1] > 80:
        l -= 1
    reg = hsv[yy - 9:yy + 9, max(l - 30, 0):max(l - 2, 1)].astype(int)
    H, S, V = reg[..., 0], reg[..., 1], reg[..., 2]
    gold = int(((H >= 15) & (H <= 35) & (S > 110) & (V > 150)).sum())
    red = int((((H <= 12) | (H >= 160)) & (S > 110) & (V > 110)).sum())
    silver = int(((S < 45) & (V > 165)).sum())
    if red > 30 and red > gold:
        return 1
    if silver > 50:
        return 2
    if gold > 60:
        return 3
    return None
