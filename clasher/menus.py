# menu screens

from __future__ import annotations

import cv2
import numpy as np

# hsv ranges for the button colors
BLUE = (np.array([95, 120, 150]), np.array([115, 255, 255]))
RED = (np.array([0, 120, 150]), np.array([8, 255, 255]))


def _buttons(frame: np.ndarray, rng, min_area_frac: float = 0.006):
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, *rng)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if area >= min_area_frac * w * h and 1.5 < bw / max(bh, 1) < 4.0:
            out.append((area, (cents[i][0] / w, cents[i][1] / h)))
    return sorted(out, reverse=True)


def find_confirm_dialog(frame: np.ndarray):
    blues, reds = _buttons(frame, BLUE), _buttons(frame, RED)
    for _, (bx, by) in blues:
        for _, (rx, ry) in reds:
            if abs(by - ry) < 0.02 and rx < bx:  # side by side, No on the left
                return bx, by
    return None


# --- getting into a training camp match ---
import time

from .ocr import find_exact, find_text, read_text

HAMBURGER = (0.911, 0.192)  # ☰ on home, top right under the gems
BATTLE_TAB = (0.5, 0.945)   # crossed swords in the bottom tab bar -> home screen


def classify(frame: np.ndarray, items=None) -> str:
    # 'battle' | 'confirm' | 'end' | 'menu_open' | 'home' | 'unknown'
    items = items if items is not None else read_text(frame)
    if find_text(items, "next:") and find_text(items, "max:"):
        return "battle"
    if find_confirm_dialog(frame):
        return "confirm"
    if find_text(items, "training camp"):
        return "menu_open"
    if find_text(items, "pass royale"):
        return "home"
    if find_exact(items, "ok"):
        return "end"
    return "unknown"


def start_training(screen, timeout: float = 45.0, log=print) -> bool:
    screen.focus()
    t0 = time.time()
    unknown = 0
    while time.time() - t0 < timeout:
        frame = screen.grab()
        items = read_text(frame)
        state = classify(frame, items)
        log(f"[nav] {state}")
        if state == "battle":
            return True
        unknown = unknown + 1 if state == "unknown" else 0
        if unknown >= 3:   # some other screen (shop, clan etc), go back to the battle tab
            screen.tap(*BATTLE_TAB)
            unknown = 0
            time.sleep(1.2)
            continue
        if state == "confirm":
            screen.tap(*find_confirm_dialog(frame))
        elif state == "menu_open":
            screen.tap(*find_text(items, "training camp"))
        elif state == "home":
            screen.tap(*HAMBURGER)
        elif state == "end":
            screen.tap(*find_exact(items, "ok"))
        time.sleep(1.2)
    return False
