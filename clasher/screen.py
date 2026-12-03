# capture + tap the iphone mirroring window, coords normalized to the phone screen

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import Quartz

OWNER = "iPhone Mirroring"


@dataclass
class Window:
    wid: int
    x: float  # window origin in screen points
    y: float
    w: float
    h: float


def find_window() -> Window:
    infos = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID
    )
    best = None
    for info in infos:
        if info.get("kCGWindowOwnerName") != OWNER or info.get("kCGWindowLayer", 0) != 0:
            continue
        b = info["kCGWindowBounds"]
        if best is None or b["Width"] * b["Height"] > best.w * best.h:
            best = Window(info["kCGWindowNumber"], b["X"], b["Y"], b["Width"], b["Height"])
    if best is None:
        raise RuntimeError("iPhone Mirroring window not found - is it open and visible?")
    return best


class Screen:
    def __init__(self) -> None:
        self.win = find_window()
        self.scale = 1.0  # pixels per point (2.0 on Retina)
        self.crop = None  # (x0, y0, x1, y1) of the phone screen in window pixels

    # --- capture ---
    def _grab_window(self) -> np.ndarray:
        img = Quartz.CGWindowListCreateImage(
            Quartz.CGRectNull,
            Quartz.kCGWindowListOptionIncludingWindow,
            self.win.wid,
            Quartz.kCGWindowImageBoundsIgnoreFraming,
        )
        if img is None:
            # window id might've changed (mirroring reconnected)
            self.win = find_window()
            raise RuntimeError("capture failed; Screen Recording permission or window lost")
        w, h = Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img)
        bpr = Quartz.CGImageGetBytesPerRow(img)
        data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img))
        arr = np.frombuffer(data, np.uint8).reshape(h, bpr // 4, 4)[:, :w, :3]  # BGRA -> BGR
        self.scale = w / self.win.w
        return arr

    def _find_crop(self, full: np.ndarray) -> tuple[int, int, int, int]:
        # phone sits in a black bezel, measure it on the middle row (dynamic island messes up the top)
        lum = full.mean(axis=2)
        h, w = lum.shape
        cols = np.where(lum[h // 2] > 8)[0]
        if len(cols) == 0:
            return 0, 0, w, h
        pad = int(cols[0])
        return pad, pad, w - pad, h - pad

    def grab(self) -> np.ndarray:
        # window might get moved/resized mid run, recheck every 2s
        now = time.time()
        if now - getattr(self, "_last_check", 0) > 2.0:
            self._last_check = now
            try:
                w = find_window()
                if (w.x, w.y, w.w, w.h, w.wid) != (self.win.x, self.win.y, self.win.w, self.win.h, self.win.wid):
                    self.win, self.crop = w, None
            except RuntimeError:
                pass
        full = self._grab_window()
        if self.crop is None:
            self.crop = self._find_crop(full)
        x0, y0, x1, y1 = self.crop
        return np.ascontiguousarray(full[y0:y1, x0:x1])

    def recalibrate(self) -> None:
        self.win = find_window()
        self.crop = None

    # --- input ---
    def to_screen_points(self, nx: float, ny: float) -> tuple[float, float]:
        if self.crop is None:
            self.grab()
        x0, y0, x1, y1 = self.crop
        px = x0 + nx * (x1 - x0)
        py = y0 + ny * (y1 - y0)
        return self.win.x + px / self.scale, self.win.y + py / self.scale

    def _mouse(self, kind, x: float, y: float) -> None:
        ev = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def tap(self, nx: float, ny: float, hold: float = 0.04) -> None:
        x, y = self.to_screen_points(nx, ny)
        self._mouse(Quartz.kCGEventMouseMoved, x, y)
        time.sleep(0.01)
        self._mouse(Quartz.kCGEventLeftMouseDown, x, y)
        time.sleep(hold)
        self._mouse(Quartz.kCGEventLeftMouseUp, x, y)

    def drag(self, a: tuple[float, float], b: tuple[float, float], dur: float = 0.12, steps: int = 8) -> None:
        ax, ay = self.to_screen_points(*a)
        bx, by = self.to_screen_points(*b)
        self._mouse(Quartz.kCGEventMouseMoved, ax, ay)
        self._mouse(Quartz.kCGEventLeftMouseDown, ax, ay)
        for i in range(1, steps + 1):
            t = i / steps
            time.sleep(dur / steps)
            self._mouse(Quartz.kCGEventLeftMouseDragged, ax + (bx - ax) * t, ay + (by - ay) * t)
        self._mouse(Quartz.kCGEventLeftMouseUp, bx, by)

    def focus(self) -> None:
        from AppKit import NSRunningApplication, NSApplicationActivateIgnoringOtherApps

        for app in NSRunningApplication.runningApplicationsWithBundleIdentifier_("com.apple.ScreenContinuity"):
            app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
            time.sleep(0.3)
            return
