# in-battle reading. numbers measured on the 620x1404 mirroring frame

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

FRAME_W, FRAME_H = 620, 1404

# hand: 4 card slots + the card art band, in ref pixels
SLOT_X = [(140, 245), (258, 362), (374, 478), (490, 596)]
ART_Y = (1195, 1290)
CARD_TAP_Y = 1250 / FRAME_H

# this the elixir bar thingie. 0 elixir at x=165, ~43.3px each. eyeballed, change later
ELIXIR_ROW = 1350
ELIXIR_X0, ELIXIR_PX = 165, 43.3

# arena grid 18x32, y=0 is their back wall. tiles are 32.7 wide x 25 tall (camera tilt)
# princess towers on x 3.5 / 14.5, river row 16, kings rows 2 + 30
TILE_W, TILE_H = 32.7, 25.0
GRID_X0, GRID_Y0 = 15.5, 280.0

CARD_DIR = Path(__file__).resolve().parent.parent / "data" / "cards"
UNKNOWN_DIR = CARD_DIR.parent / "unknown"


def _ref(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    return frame


def read_elixir(frame: np.ndarray) -> float:
    f = _ref(frame)
    row = cv2.cvtColor(f[ELIXIR_ROW : ELIXIR_ROW + 1], cv2.COLOR_BGR2HSV)[0]
    purple = (row[:, 0] > 135) & (row[:, 0] < 165) & (row[:, 1] > 120) & (row[:, 2] > 150)
    xs = np.where(purple[ELIXIR_X0:])[0]
    if len(xs) == 0:
        return 0.0
    return float(np.clip(xs.max() / ELIXIR_PX, 0, 10))


def slot_art(frame: np.ndarray, i: int) -> np.ndarray:
    f = _ref(frame)
    a, b = SLOT_X[i]
    return f[ART_Y[0] : ART_Y[1], a + 10 : b - 10]


class CardReader:
    def __init__(self, threshold: float = 0.6, card_dir: Path | None = None):
        self.threshold = threshold
        self.templates = {}
        # a few templates per card is fine: <card>__<tag>.png
        for p in (card_dir or CARD_DIR).glob("*.png"):
            if not p.stem.startswith("next_"):
                g = cv2.equalizeHist(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY))
                self.templates[p.stem] = g

    def identify(self, art: np.ndarray) -> tuple[str | None, float]:
        best, score = None, -1.0
        # cards go dim when you can't afford em, so normalize brightness first
        a = cv2.equalizeHist(cv2.cvtColor(art, cv2.COLOR_BGR2GRAY))
        for name, tpl in self.templates.items():
            t = cv2.resize(tpl, (a.shape[1], a.shape[0]))
            s = float(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)[0, 0])
            if s > score:
                best, score = name, s
        card = best.split("__")[0].replace("_grey", "") if best else None
        if score < self.threshold or card == "empty":
            return None, score
        return card, score

    def read_hand(self, frame: np.ndarray, save_unknown: bool = True) -> list[str | None]:
        hand = []
        for i in range(4):
            art = slot_art(frame, i)
            name, score = self.identify(art)
            if name is None and save_unknown and art.mean() > 40:
                os.makedirs(UNKNOWN_DIR, exist_ok=True)
                cv2.imwrite(str(UNKNOWN_DIR / f"slot{i}_{int(score * 100)}_{id(art)}.png"), art)
            hand.append(name)
        return hand


def slot_tap(i: int) -> tuple[float, float]:
    a, b = SLOT_X[i]
    return (a + b) / 2 / FRAME_W, CARD_TAP_Y


def tile_to_norm(tx: float, ty: float) -> tuple[float, float]:
    # tile centres look like (3.5, 20.5)
    return (GRID_X0 + tx * TILE_W) / FRAME_W, (GRID_Y0 + ty * TILE_H) / FRAME_H


def norm_to_tile(nx: float, ny: float) -> tuple[float, float]:
    return (nx * FRAME_W - GRID_X0) / TILE_W, (ny * FRAME_H - GRID_Y0) / TILE_H


def play(screen, slot: int, tile: tuple[float, float]) -> None:
    import time

    screen.tap(*slot_tap(slot))
    time.sleep(0.08)
    screen.tap(*tile_to_norm(*tile))


# --- enemy troops ---
STATIC_RED_PATH = CARD_DIR.parent / "static_red.png"
_static_red = None
ARENA_Y = (160, 1165)


def find_enemies(frame: np.ndarray, min_area: int = 20) -> list[tuple[float, float, int]]:
    global _static_red
    if _static_red is None:
        _static_red = cv2.imread(str(STATIC_RED_PATH), cv2.IMREAD_GRAYSCALE)
    f = _ref(frame)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h < 6) | (h > 172)) & (s > 150) & (v > 150)).astype(np.uint8)
    m[: ARENA_Y[0]] = 0
    m[ARENA_Y[1] :] = 0
    if _static_red is not None:
        m[_static_red > 0] = 0
    n, _, stats, cents = cv2.connectedComponentsWithStats(m)
    pts = [(cents[i][0], cents[i][1], stats[i, 4]) for i in range(1, n) if stats[i, 4] >= min_area]
    clusters: list[list] = []
    for x, y, a in pts:
        for c in clusters:
            if abs(c[0] / c[2] - x) < 65 and abs(c[1] / c[2] - y) < 65:
                c[0] += x; c[1] += y; c[2] += 1; c[3] += a
                break
        else:
            clusters.append([x, y, 1, a])
    out = []
    for sx, sy, k, a in clusters:
        cx, cy = sx / k, sy / k + 20
        tx, ty = norm_to_tile(cx / FRAME_W, cy / FRAME_H)
        out.append((tx, ty, k))
    return out


# --- timer + tower hp ---
import re as _re

TIMER_BOX = (505, 150, 618, 218)
# hp number boxes, right of the level badge
TOWER_HP_BOX = {
    "enemy_left": (100, 288, 190, 322),
    "enemy_right": (460, 288, 550, 322),
    "my_left": (100, 902, 190, 936),
    "my_right": (460, 902, 550, 936),
}


def _ocr_crop(frame, box, scale=3):
    from .ocr import read_text

    f = _ref(frame)
    x0, y0, x1, y1 = box
    crop = cv2.resize(f[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return " ".join(t for t, _, _ in read_text(crop))


def read_timer(frame) -> int | None:
    text = _ocr_crop(frame, TIMER_BOX).replace("O", "0").replace("o", "0")
    m = _re.search(r"(\d):(\d\d)", text)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


TOWER_MAX_HP = 4424


def tower_bar_fraction(frame, key: str) -> float | None:
    f = _ref(frame)
    x0, y0, x1, y1 = TOWER_HP_BOX[key]
    reg = f[y0 + 2:y0 + 26, x0:x1 + 15]
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV).astype(np.int16)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if key.startswith("enemy"):
        fill = (H > 166) & (H < 179) & (S > 120) & (V > 140)
    else:
        fill = (H > 95) & (H < 115) & (S > 120) & (V > 150)
    lost = (S > 50) & (V >= 40) & (V < 125)
    best = None
    for r in range(fill.shape[0]):
        cols = np.where(fill[r])[0]
        if len(cols) < 3:
            run = 0
            start = None
        else:
            start, run = cols[0], cols[-1] - cols[0] + 1
        # lost part = dark run right after the fill
        e0 = (start + run) if start is not None else 0
        e = e0
        while e < lost.shape[1] and (lost[r, e] or (e - e0) < 2):
            e += 1
        empty = max(0, e - e0 - 0)
        total = run + empty
        if total >= 40 and (best is None or total > best[1]):
            best = (run, total)
    if best is None:
        return None
    return best[0] / best[1]


def read_tower_hp(frame) -> dict[str, int | None]:
    # ocr drops digits sometimes, the bar double checks it
    out = {}
    for k, box in TOWER_HP_BOX.items():
        x0, y0, x1, y1 = box
        ocr = None
        for b in (box, (x0 - 30, y0 - 8, x1 + 10, y0 + 16), (x0 - 30, y0 - 6, x1 + 10, y1)):
            text = _ocr_crop(frame, b)
            text = text.replace("S", "5").replace("O", "0").replace("I", "1").replace("l", "1")
            for tok in _re.findall(r"\d+", text):
                tok = tok[-4:]
                if len(tok) >= 3 and int(tok) <= TOWER_MAX_HP and (ocr is None or len(tok) > len(str(ocr))):
                    ocr = int(tok)
        frac = tower_bar_fraction(frame, k)
        est = int(frac * TOWER_MAX_HP) if frac is not None else None
        # bar reads ~20% low (badge covers it) so it only vetoes way-off ocr like 2190 -> 219
        if ocr is not None and est is not None and est > 1.6 * ocr + 500:
            out[k] = int(est * 1.15)
        elif ocr is not None:
            out[k] = ocr
        elif frac is not None and 0.05 < frac < 0.95:
            out[k] = int(est * 1.15)
        else:
            out[k] = None
    return out
    return out


def selected_slot(frame: np.ndarray) -> int | None:
    f = _ref(frame)
    for i, (a, b) in enumerate(SLOT_X):
        if f[1162:1171, a + 15 : b - 15].mean() > 200:
            return i
    return None
