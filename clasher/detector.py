# unit detection with katacr's yolov8 models (github.com/wty-yy/KataCR, MIT)

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "KataCR"))

import torch  # noqa: E402
import torchvision  # noqa: E402
from ultralytics.engine.model import Model  # noqa: E402

from katacr.constants.label_list import idx2unit, unit2idx  # noqa: E402
from katacr.yolov8.custom_model import CRDetectionModel  # noqa: E402
from katacr.yolov8.custom_predict import CRDetectionPredictor  # noqa: E402

from .battle import FRAME_H, FRAME_W, _ref, norm_to_tile  # noqa: E402
from .units import Unit, info  # noqa: E402

MODELS = [ROOT / "vendor" / "models" / "detector1_v0.7.13.pt", ROOT / "vendor" / "models" / "detector2_v0.7.13.pt"]

# arena crop (ref px), centered on the river. katacr trained on 568x896
ARENA_CROP = (12, 211, 608, 1151)
DET_SIZE = (576, 896)  # w, h (multiple of 32)


class _YOLO_CR(Model):
    def __init__(self, model):
        super().__init__(model=model, task=None, verbose=False)

    @property
    def task_map(self):
        return {"detect": {"model": CRDetectionModel, "predictor": CRDetectionPredictor}}


@dataclass
class Det:
    name: str          # detector class, e.g. "balloon"
    enemy: bool
    conf: float
    tx: float          # tile coords of the unit's footprint centre
    ty: float
    box: tuple         # (x0, y0, x1, y1) in reference-frame pixels
    u: Unit
    hp: float = 1.0    # hp left from the red bar (1.0 if no bar)

    @property
    def lane(self) -> str:
        return "left" if self.tx < 9 else "right"


def health_fraction(frame: np.ndarray, box) -> float:
    # no bar = full hp
    X0, Y0, X1, Y1 = [int(v) for v in box]
    h, w = frame.shape[:2]
    x0, x1 = max(X0 - 15, 0), min(X1 + 30, w)
    y0, y1 = max(Y0 - 12, 0), min(Y0 + 45, h)
    if x1 - x0 < 10 or y1 - y0 < 6:
        return 1.0
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).astype(np.int16)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    fill = (H > 166) & (H < 179) & (S > 140) & (V > 150)
    lost = (H > 150) & (S > 70) & (V >= 60) & (V < 125)
    best = None
    for r in range(fill.shape[0]):
        row_f, row_l = fill[r], lost[r]
        c = 0
        while c < len(row_f):
            if not row_f[c]:
                c += 1
                continue
            s0 = c
            while c < len(row_f) and row_f[c]:
                c += 1
            run = c - s0
            g = c
            while g < min(c + 2, len(row_l)) and not row_l[g] and not row_f[g]:
                g += 1  # 1-2 px divider between fill and lost part
            e = g
            while e < len(row_l) and row_l[e]:
                e += 1
            empty = e - g
            if run >= 6 and (best is None or run + empty > best[0] + best[1]):
                best = (run, empty)
    if best is None or best[0] + best[1] < 18:   # no bar (full health) or just the badge
        return 1.0
    run, empty = best
    return float(run / (run + empty))


class Detector:
    def __init__(self, conf: float = 0.55, device: str | None = None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.models = [_YOLO_CR(str(p)) for p in MODELS]
        self.conf = conf

    def detect(self, frame: np.ndarray) -> list[Det]:
        f = _ref(frame)
        x0, y0, x1, y1 = ARENA_CROP
        crop = f[y0:y1, x0:x1]
        sx, sy = (x1 - x0) / DET_SIZE[0], (y1 - y0) / DET_SIZE[1]
        img = cv2.resize(crop, DET_SIZE)
        preds = []
        for m in self.models:
            r = m.predict(img, verbose=False, conf=self.conf, device=self.device)[0]
            b = r.orig_boxes.clone()
            for i in range(len(b)):
                b[i, 5] = unit2idx[r.names[int(b[i, 5])]]
            preds.append(b)
        if not preds or sum(len(p) for p in preds) == 0:
            self.last_towers = set()
            return []
        p = torch.cat(preds, 0).reshape(-1, 7).cpu()
        towers = set()
        keep = torchvision.ops.nms(p[:, :4], p[:, 4], iou_threshold=0.6)
        out = []
        for row in p[keep].numpy():
            bx0, by0, bx1, by1, conf, cls, bel = row
            name = idx2unit[int(cls)]
            u = info(name)
            if name in ("queen-tower", "king-tower", "cannoneer-tower", "dagger-duchess-tower"):
                cx = x0 + (bx0 + bx1) / 2 * sx
                side = "enemy" if bel else "my"
                if name == "king-tower":
                    towers.add(f"{side}_king")
                else:
                    towers.add(f"{side}_{'left' if cx < FRAME_W / 2 else 'right'}")
                continue
            if u.kind == "ui":
                continue
            # back to ref px, units stand at the bottom middle of the box
            X0, X1 = x0 + bx0 * sx, x0 + bx1 * sx
            Y0, Y1 = y0 + by0 * sy, y0 + by1 * sy
            # flyers get drawn way above their shadow, ~0.38 box heights. close enough
            foot_y = Y1 + (Y1 - Y0) * 0.38 if u.air else Y1 - (Y1 - Y0) * 0.15
            tx, ty = norm_to_tile(((X0 + X1) / 2) / FRAME_W, foot_y / FRAME_H)
            hp = health_fraction(f, (X0, Y0, X1, Y1)) if bel else 1.0
            out.append(Det(name, bool(bel), float(conf), tx, ty, (X0, Y0, X1, Y1), u, hp))
        self.last_towers = towers
        return out


class AsyncDetector:
    def __init__(self, screen, detector: Detector | None = None):
        self.s = screen
        self.det = detector or Detector()
        self.latest: list[Det] = []
        self.latest_t = 0.0
        self.latest_frame = None
        self.ms = 0.0
        self.tower_seen = {}
        self._stop = False
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop = True

    def _run(self):
        while not self._stop:
            try:
                frame = self.s.grab()
                t = time.time()
                dets = self.det.detect(frame)
                with self._lock:
                    self.latest, self.latest_t, self.latest_frame = dets, t, frame
                    for k in getattr(self.det, "last_towers", ()):
                        self.tower_seen[k] = t
                    self.ms = (time.time() - t) * 1000
            except Exception as e:  # keep the bot alive if a frame blows up
                print("[detector]", e)
                time.sleep(0.2)

    def get(self):
        with self._lock:
            return list(self.latest), self.latest_t
