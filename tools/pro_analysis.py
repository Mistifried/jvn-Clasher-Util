# pulls card placements out of a pro hog 2.6 video
# python3 tools/pro_analysis.py <frames_dir>

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "KataCR"))

import torch  # noqa: E402
import torchvision  # noqa: E402

from clasher.detector import Detector  # noqa: E402
from clasher.units import info  # noqa: E402

PANEL = (0, 980, 0, 1080)          # arena panel in the 1920x1080 stream layout
SIZE = (576, 896)
OURS = {"cannon", "musketeer", "ice-golem", "hog-rider", "skeleton", "skeleton-evolution",
        "ice-spirit", "ice-spirit-evolution", "fireball", "the-log"}
# tower box centres in OUR tile system (measured on our frames)
REF = {("enemy", "left"): (3.5, 4.6), ("enemy", "right"): (14.5, 4.6),
       ("my", "left"): (3.5, 24.75), ("my", "right"): (14.5, 24.75)}


def detect(det: Detector, img):
    preds = []
    names = {}
    for m in det.models:
        r = m.predict(cv2.resize(img, SIZE), verbose=False, conf=0.5, device=det.device)[0]
        b = r.orig_boxes.clone()
        for i in range(len(b)):
            n = r.names[int(b[i, 5])]
            names.setdefault(n, len(names))
            b[i, 5] = names[n]
        preds.append(b)
    if not preds or sum(len(p) for p in preds) == 0:
        return []
    p = torch.cat(preds, 0).reshape(-1, 7).cpu()
    keep = torchvision.ops.nms(p[:, :4], p[:, 4], 0.6)
    inv = {v: k for k, v in names.items()}
    out = []
    for x0, y0, x1, y1, conf, c, bel in p[keep].numpy():
        out.append((inv[int(c)], int(bel), float(conf), (x0, y0, x1, y1)))
    return out


def main(frames_dir: str):
    det = Detector(conf=0.5)
    files = sorted(glob.glob(f"{frames_dir}/*.jpg"))
    fx = fy = None   # pixel->tile linear maps (a, b): tile = a*px + b
    prev_friendly: list = []
    events = []
    for k, path in enumerate(files):
        f = cv2.imread(path)
        if f is None:
            continue
        x0, x1, y0, y1 = PANEL
        img = f[y0:y1, x0:x1]
        res = detect(det, img)
        # --- fit mapping from the towers ---
        pts = []
        for n, bel, conf, (a, b, c, d) in res:
            if n == "queen-tower":
                cx, cy = (a + c) / 2, (b + d) / 2
                side = "enemy" if bel else "my"
                lane = "left" if cx < SIZE[0] / 2 else "right"
                pts.append((cx, cy, *REF[(side, lane)]))
        if len(pts) >= 3:
            P = np.array(pts)
            if np.ptp(P[:, 0]) > 50 and np.ptp(P[:, 1]) > 50:
                ax = np.polyfit(P[:, 0], P[:, 2], 1)
                ay = np.polyfit(P[:, 1], P[:, 3], 1)
                fx, fy = (ax, ay) if fx is None else (0.8 * fx + 0.2 * ax, 0.8 * fy + 0.2 * ay)
        if fx is None:
            continue
        units = []
        for n, bel, conf, (a, b, c, d) in res:
            u = info(n)
            if u.kind == "ui" or "tower" in n or n in ("bar", "bar-level", "elixir", "text", "emote", "clock"):
                continue
            h = d - b
            foot = d + 0.38 * h if u.air else d - 0.15 * h
            tx = float(np.polyval(fx, (a + c) / 2))
            ty = float(np.polyval(fy, foot))
            units.append({"name": n, "enemy": bool(bel), "conf": round(conf, 2), "tx": round(tx, 1), "ty": round(ty, 1)})
        friendly = [u for u in units if not u["enemy"] and u["name"] in OURS]
        enemies = [u for u in units if u["enemy"]]
        for u in friendly:
            new = all(not (p["name"] == u["name"] and math.hypot(p["tx"] - u["tx"], p["ty"] - u["ty"]) < 3.5)
                      for p in prev_friendly)
            if new and u["conf"] >= 0.6:
                events.append({"t": Path(path).stem, "card": u["name"], "tx": u["tx"], "ty": u["ty"],
                               "enemies": enemies})
        prev_friendly = friendly + [p for p in prev_friendly if p.get("_age", 0) < 1]
        for p in prev_friendly:
            p["_age"] = p.get("_age", 0) + 1
        if k % 100 == 0:
            print(f"{k}/{len(files)} frames, {len(events)} placements", flush=True)
    out = ROOT / "data" / "pro_placements.json"
    out.write_text(json.dumps({"mapping": {"fx": list(fx), "fy": list(fy)}, "events": events}, indent=1))
    print("saved", out, len(events), "placements")


if __name__ == "__main__":
    main(sys.argv[1])
