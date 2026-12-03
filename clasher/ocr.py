# text reading with apple vision, all on device

from __future__ import annotations

import cv2
import numpy as np
import Quartz
import Vision
from Foundation import NSData


def _cgimage(frame: np.ndarray):
    ok, png = cv2.imencode(".png", frame)
    data = NSData.dataWithBytes_length_(png.tobytes(), len(png))
    src = Quartz.CGImageSourceCreateWithData(data, None)
    return Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)


def read_text(frame: np.ndarray, fast: bool = False):
    # coords normalized, origin top-left
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(
        Vision.VNRequestTextRecognitionLevelFast if fast else Vision.VNRequestTextRecognitionLevelAccurate
    )
    req.setUsesLanguageCorrection_(False)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(_cgimage(frame), None)
    handler.performRequests_error_([req], None)
    out = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        box = obs.boundingBox()  # normalized, origin bottom-left
        cx = box.origin.x + box.size.width / 2
        cy = 1 - (box.origin.y + box.size.height / 2)
        out.append((str(cand[0].string()), (cx, cy), float(cand[0].confidence())))
    return out


def find_text(items, needle: str):
    n = needle.lower()
    for text, centre, _ in items:
        if n in text.lower():
            return centre
    return None


def find_exact(items, word: str):
    w = word.lower()
    for text, centre, _ in items:
        if text.strip().lower() == w:
            return centre
    return None
