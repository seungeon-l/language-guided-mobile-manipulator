"""SIFT labeler on synthetic images (needs opencv with SIFT; skipped otherwise)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
cv2 = pytest.importorskip('cv2')

from project.sift_label import SiftLabeler  # noqa: E402
from project.world_state import LABELS, UNKNOWN  # noqa: E402


def test_sift_picks_the_right_label(tmp_path):
    rng = np.random.default_rng(0)
    imgs = {}
    for lb in LABELS:
        img = np.full((400, 400, 3), 255, np.uint8)
        for _ in range(60):
            c = tuple(int(x) for x in rng.integers(0, 255, 3))
            p, q = (tuple(int(x) for x in rng.integers(0, 400, 2)) for _ in range(2))
            cv2.rectangle(img, p, q, c, int(rng.integers(1, 6)))
        cv2.imwrite(str(tmp_path / f'{lb}.png'), img)
        imgs[lb] = img
    sl = SiftLabeler(str(tmp_path), log=lambda *a: None)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [400, 0], [400, 400], [0, 400]]),
                                    np.float32([[150, 90], [460, 120], [450, 400], [140, 380]]))
    for lb in ('horse', 'zebra'):
        scene = cv2.warpPerspective(imgs[lb], H, (640, 480), borderValue=(128, 128, 128))
        assert sl.label([scene])[0] == lb
    assert sl.label([np.full((480, 640, 3), 128, np.uint8)])[0] == UNKNOWN
