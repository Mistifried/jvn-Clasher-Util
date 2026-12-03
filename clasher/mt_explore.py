# one-off: figuring out merge tactics gestures

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .ocr import find_exact, find_text, read_text
from .screen import Screen

OUT = Path(__file__).resolve().parent.parent / "data" / "mt_explore"


def blue_bars(f):
    h, w = f.shape[:2]
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (98, 130, 170), (110, 255, 255))
    m[: int(0.40 * h)] = 0
    m[int(0.86 * h):] = 0
    m[:, int(0.82 * w):] = 0   # our ruler's HP bar on the right
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        bw, bh = st[i, 2], st[i, 3]
        if 25 < bw < 80 and 4 <= bh <= 16:
            out.append((cen[i][0] / w, cen[i][1] / h))
    return sorted(out, key=lambda p: p[1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = Screen()
    s.focus()
    k = [0]

    def snap(tag):
        f = s.grab()
        k[0] += 1
        cv2.imwrite(str(OUT / f"{k[0]:02d}_{tag}.png"), f)
        return f

    t0 = time.time()
    pressed = False
    while time.time() - t0 < 120:
        f = s.grab()
        items = read_text(f)
        txt = [t.lower() for t, _, _ in items]
        if any("deploy phase" in t for t in txt):
            break
        if find_exact(items, "leave"):
            s.tap(*find_exact(items, "leave"))
        elif find_exact(items, "ok"):
            s.tap(*find_exact(items, "ok"))
        elif find_exact(items, "battle") and not pressed and find_text(items, "pass royale"):
            s.tap(0.5, 0.80)
            pressed = True
        print(round(time.time() - t0), txt[:8], flush=True)
        time.sleep(1.0)
    f = snap("deploy")
    bars = blue_bars(f)
    print("bars", bars, flush=True)
    if not bars:
        return
    bx, by = bars[0]
    unit = (bx, by + 0.035)
    s.tap(*unit, hold=0.08)
    time.sleep(0.8)
    snap("tap_unit")
    s.tap(0.5, 0.30)  # dismiss
    time.sleep(0.5)
    s.drag(unit, (bx, by + 0.035 - 0.06), dur=0.4, steps=16)
    time.sleep(0.8)
    f = snap("moved")
    print("bars after move", blue_bars(f), flush=True)
    # hold-drag in case a quick drag gets ignored
    bars = blue_bars(f)
    if bars:
        bx, by = bars[0]
        unit = (bx, by + 0.035)
    s.drag(unit, (0.48, 0.93), dur=0.6, steps=20)
    time.sleep(0.8)
    f = snap("sold")
    print([t for t, _, _ in read_text(f)], flush=True)
    for i in range(6):
        time.sleep(2)
        snap(f"after{i}")


if __name__ == "__main__":
    main()
