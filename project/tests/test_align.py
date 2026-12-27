"""Offline tests for the side wall fit in align.py (no ROS): python3 -m pytest tests -q"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from project.align import fit_side  # noqa: E402


def zone_scan(left, right, front, yaw_deg=0.0):
    """LiDAR (angles rel. to front, ranges) in a zone: side walls and a table ahead; robot turned yaw_deg left."""
    rel = np.radians(np.arange(-180, 180, 1.0))
    c, s = np.cos(rel), np.sin(rel)
    with np.errstate(divide='ignore'):
        r = np.min([np.where(c > 1e-6, front / c, 9), np.where(s > 1e-6, left / s, 9),
                    np.where(s < -1e-6, -right / s, 9)], axis=0)
    r = r + np.random.default_rng(2).normal(0, 0.003, rel.size)
    return (rel - math.radians(yaw_deg) + math.pi) % (2 * math.pi) - math.pi, r


def side(rel, r, sign, front):
    sel = (np.sign(rel) == sign) & (np.abs(np.abs(rel) - math.pi / 2) <= math.radians(70))
    return fit_side(rel[sel], r[sel], front)


def test_distances():
    rel, r = zone_scan(left=0.18, right=0.26, front=0.17)
    assert abs(side(rel, r, +1, 0.17)[0] - 0.18) < 0.01
    assert abs(side(rel, r, -1, 0.17)[0] - 0.26) < 0.01


def test_angle_says_turn_back():
    for yaw in (-8.0, 6.0):
        rel, r = zone_scan(left=0.35, right=0.35, front=0.45, yaw_deg=yaw)
        for sign in (+1, -1):
            _, err = side(rel, r, sign, 0.45)
            assert abs(math.degrees(err) + yaw) < 1.0, (yaw, sign, math.degrees(err))


def test_no_side_wall():
    rel, r = zone_scan(left=5.0, right=0.25, front=0.17)
    assert side(rel, r, +1, 0.17) is None          # only the table edge corner


def test_front_dist_ignores_side_walls():
    from types import SimpleNamespace
    from project.align import Base
    b = Base.__new__(Base)                       # no ROS: only the scan maths
    b.front_angle = 0.0
    # narrow table (0.3 m wide) 0.5 m ahead, wall behind it at 0.9 m, side walls 0.35 m away
    rel = np.radians(np.arange(-180, 180, 0.5))
    c, s = np.cos(rel), np.sin(rel)
    with np.errstate(divide='ignore'):
        table = np.where((c > 0) & (np.abs(0.5 * np.tan(rel)) < 0.15), 0.5 / c, 9)
        r = np.min([table, np.where(c > 1e-6, 0.9 / c, 9), np.where(np.abs(s) > 1e-6, 0.35 / np.abs(s), 9)], axis=0)
    b.scan = SimpleNamespace(ranges=r, angle_min=rel[0], angle_increment=math.radians(0.5),
                             range_min=0.15, range_max=12.0)
    assert abs(b.front_dist() - 0.5) < 0.01      # the table, not a side wall (0.35 m) or the back wall
