"""YOLO on the table camera: which cube colors, and whether the button / hole, are in view.

best.pt has one class per cube color plus 'red button' and 'hole'. Used by scan.py.
"""
from __future__ import annotations

from .world_state import COLORS, THINGS

MIN_CONF = 0.5


class CubeDetector:
    def __init__(self, m):
        from ultralytics import YOLO
        self.m = m
        self.model = YOLO(m.cfg['pick']['yolo_model'])
        self.name_of = {}                              # class id -> 'red' | ... | 'button' | 'hole'
        for i, n in self.model.names.items():
            n = str(n).lower()
            name = next((t for t in THINGS if t in n), None) or next((c for c in COLORS if c in n), None)
            if name:                                   # 'red button' -> 'button', not a red cube
                self.name_of[int(i)] = name
        m.log(f'[yolo] classes {dict(self.model.names)} -> {self.name_of}')

    def seen(self, frames: int = 2, images: list | None = None) -> dict:
        """{name: best conf} for names seen with conf >= MIN_CONF in at least half of the frames.

        images: use these BGR frames instead of grabbing `frames` new ones (scan: the look_wall frame).
        """
        count, best, n = {}, {}, 0
        for bgr in (images if images is not None else (self.m.fresh_frame() for _ in range(frames))):
            if bgr is None:
                continue
            n += 1
            res = self.model(bgr, verbose=False)
            if not res or res[0].boxes is None:
                continue
            names = set()
            for c, cf in zip(res[0].boxes.cls.cpu().numpy().astype(int), res[0].boxes.conf.cpu().numpy()):
                name = self.name_of.get(int(c))
                if name and cf >= MIN_CONF:
                    names.add(name)
                    best[name] = max(best.get(name, 0.0), float(cf))
            for name in names:
                count[name] = count.get(name, 0) + 1
        return {k: best[k] for k, v in count.items() if 2 * v >= n}
