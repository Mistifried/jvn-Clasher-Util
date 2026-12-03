# throwaway: greedy buys + frame logs to learn the ui

from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np

from .ocr import read_text
from .screen import Screen

OUT = Path(__file__).resolve().parent.parent / "data" / "mt_probe" / time.strftime("%Y%m%d_%H%M%S")
SHOP_X = (0.285, 0.48, 0.67)
SHOP_Y = 0.92


def green_arrow(frame, i):
    h, w = frame.shape[:2]
    x = int(SHOP_X[i] * w)
    roi = frame[int(0.86 * h):int(0.885 * h), x - int(0.06 * w):x + int(0.06 * w)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (40, 120, 120), (80, 255, 255)).mean() / 255 > 0.05


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = Screen()
    s.focus()
    t0 = time.time()
    n = 0
    while time.time() - t0 < 900:
        f = s.grab()
        items = read_text(f)
        txt = " | ".join(t for t, _, _ in items)
        n += 1
        if n % 3 == 0:
            cv2.imwrite(str(OUT / f"{n:04d}.png"), f)
        deploy = any("deploy phase" in t.lower() for t, _, _ in items)
        elixir = None
        costs = [None] * 3
        for t, (x, y), _ in items:
            if y > 0.9 and x > 0.78 and re.fullmatch(r"\d{1,2}", t.strip()):
                elixir = int(t)
            if 0.86 < y < 0.9 and re.fullmatch(r"\d", t.strip()):
                for i, sx in enumerate(SHOP_X):
                    if abs(x - (sx - 0.08)) < 0.06:
                        costs[i] = int(t)
        print(f"[{time.time()-t0:5.0f}] deploy={deploy} elixir={elixir} costs={costs} :: {txt[:160]}", flush=True)
        if deploy and elixir is not None:
            arrows = [green_arrow(f, i) for i in range(3)]
            order = sorted(range(3), key=lambda i: (not arrows[i], -(costs[i] or 0)))
            for i in order:
                c = costs[i] or 9
                if c <= elixir:
                    print(f"   buy slot {i} cost {c} merge={arrows[i]}", flush=True)
                    s.tap(SHOP_X[i], SHOP_Y)
                    time.sleep(0.8)
                    break
        if any(t.strip().lower() in ("ok", "play again") for t, _, _ in items) and not deploy:
            cv2.imwrite(str(OUT / f"end_{n:04d}.png"), f)
        time.sleep(0.4)


if __name__ == "__main__":
    main()
