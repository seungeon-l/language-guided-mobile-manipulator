"""Run once at the start: visit each zone and save what is there to world.json. No Gemini.

At each zone: short goto (Nav2, square up, LiDAR straight to stop_dist; no centring and no
blind final_move), look_wall, then on that one camera frame: SIFT matches the wall image against
reference_images/<label>.* ('unknown' if no clear match) and YOLO says which cube colors and
whether the button / hole are on the table.

    ros2 run project scan            # needs navigation.launch.py running; returns home at the end
"""
from __future__ import annotations

import time

from .world_state import COLORS, THINGS, UNKNOWN, World


def scan_zone(m, name: str, world: World):
    zone = world.zones[name]
    ok, why = m.goto(name, short=True)        # Nav2 + square up + LiDAR to stop_dist; no centring, no final_move
    if not ok:
        m.log(f'[scan] {name}: goto failed ({why}); zone left unknown')
        return

    t0 = time.time()
    m.run_ag('look_wall')
    m.base.spin(0.2)
    frame = m.fresh_frame()
    frames = [frame] if frame is not None else []

    # wall image: SIFT
    zone.label, scores = m.labeler().label(frames) if frames else (UNKNOWN, {})
    top = [(lb, round(v, 3)) for lb, v in sorted(scores.items(), key=lambda kv: -kv[1])[:3]]
    m.log(f'[scan] {name}: SIFT score {top} -> {zone.label} ({time.time() - t0:.1f} s)')

    # table: YOLO (cubes, button, hole) on the same look_wall frame
    try:
        seen = m.detector().seen(images=frames) if frames else {}
    except Exception as e:
        m.log(f'[scan] {name}: YOLO failed: {e}')
        seen = {}
    if seen:                                  # a zone starts with at most one thing: keep the most confident
        m.log(f'[scan] {name}: YOLO {seen}')
        seen = {max(seen, key=seen.get)}
    zone.cubes = {c: c in seen for c in COLORS}
    for t in THINGS:
        setattr(zone, t, t in seen)
    m.run_ag('carry')
    m.log(f'[scan] {name}: {zone.label}, cubes={zone.colors() or "none"}, '
          f'button={zone.button}, hole={zone.hole} ({time.time() - t0:.1f} s)')


def scan_all(m) -> World:
    """m is llm.Mission. Saves and returns the world."""
    t0 = time.time()
    world = World.empty(m.cfg['zones'])
    for name in m.cfg['zones']:
        scan_zone(m, name, world)
    labels = [z.label for z in world.zones.values() if z.label != UNKNOWN]
    if len(set(labels)) != len(labels):
        m.log(f'[scan] WARNING: duplicate labels {labels}')
    for t in THINGS:
        n = sum(getattr(z, t) for z in world.zones.values())
        if n != 1:
            m.log(f'[scan] WARNING: {t} seen in {n} zones')
    world.save()
    m.world = world
    m.log(f'[scan] done in {time.time() - t0:.0f} s, saved world.json\n{world.summary()}')
    return world


def main():
    from .llm import Mission
    m = Mission()
    try:
        scan_all(m)
        m.return_home()
    finally:
        m.shutdown()


if __name__ == '__main__':
    main()
