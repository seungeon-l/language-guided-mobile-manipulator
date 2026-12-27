"""Zone label from the wall image by SIFT matching against reference_images/<label>.png.

For each reference: SIFT keypoints, Lowe ratio test, then RANSAC homography. Each reference is
scored by inliers / its keypoint count (a detailed picture has more keypoints, so more chance
inliers). The best score always wins; 'unknown' only if it has fewer than MIN_INLIERS inliers.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np

from .world_state import LABELS, UNKNOWN

MIN_INLIERS = 8         # sanity floor only (raw inliers of the best picture)
RATIO = 0.75
MAX_SIDE = 640        # downscale big images for speed


def reference_dir() -> str:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reference_images')
    if os.path.isdir(here):
        return here
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('project'), 'reference_images')


def _gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = MAX_SIDE / max(g.shape[:2])
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


class SiftLabeler:
    def __init__(self, folder: str | None = None, log=print):
        self.sift = cv2.SIFT_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.refs = {}
        self.log = log
        folder = folder or reference_dir()
        for path in sorted(glob.glob(os.path.join(folder, '*'))):
            label, ext = os.path.splitext(os.path.basename(path))
            if label.lower() not in LABELS or ext.lower() not in ('.png', '.jpg', '.jpeg'):
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            kp, des = self.sift.detectAndCompute(_gray(img), None)
            if des is not None and len(kp) >= 4:
                self.refs[label.lower()] = (kp, des)
        missing = [lb for lb in LABELS if lb not in self.refs]
        log(f'[sift] {len(self.refs)} reference images from {folder}'
            + (f'; missing {missing}' if missing else ''))

    def inliers(self, kp, des, ref) -> int:
        rkp, rdes = ref
        good = []
        for pair in self.matcher.knnMatch(rdes, des, k=2):
            if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
                good.append(pair[0])
        if len(good) < 4:
            return 0
        src = np.float32([rkp[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        return 0 if H is None else int(mask.sum())

    def scores(self, bgr) -> dict:
        kp, des = self.sift.detectAndCompute(_gray(bgr), None)
        if des is None or len(kp) < 4:
            return {}
        return {lb: self.inliers(kp, des, ref) for lb, ref in self.refs.items()}

    def label(self, frames) -> tuple[str, dict]:
        """Best label over one or more BGR frames (inliers summed). Returns (label, scores)."""
        total = {}
        for f in frames:
            for lb, n in self.scores(f).items():
                total[lb] = total.get(lb, 0) + n
        if not total:
            return UNKNOWN, total
        norm = {lb: n / len(self.refs[lb][0]) for lb, n in total.items()}
        self.log('[sift] ' + ', '.join(f'{lb} {total[lb]}/{len(self.refs[lb][0])}={norm[lb]:.3f}'
                                       for lb in sorted(norm, key=norm.get, reverse=True)))
        best = max(norm, key=norm.get)
        return (best if total[best] >= MIN_INLIERS else UNKNOWN), norm
