"""Type an action and see if it works. Uses the same ACTIONS as the mission.

    ros2 run project try_action            # navigation.launch.py running in another terminal
    ros2 run project try_action --no-nav   # arm/LiDAR only, without Nav2

Commands:
    goto <zone|label>    pick <color>    place    stack
    insert_in_hole       push_button     return_home
    nav <zone|label|home> Nav2 only (back_up first unless at home), no approach / squaring, arm not moved
    approach [straight]  square up, drive to stop_dist, center, final_move blind (straight: no square/center)
    square               turn until parallel to the side walls
    center               slide sideways to the middle between the side walls
    side                 print each side wall's distance and angle, do not move
    back [m]             back_up (default backup_dist)
    front                closest LiDAR point (raw angle) and front distance: calibrate front_angle_deg
    lidar                whole scan: angle range, and the nearest point in every 30 deg slice (raw angles)
    ag <name>            run any action group, e.g. ag look_table
    open | close         gripper
    grip                 read gripper pulse
    cubes                YOLO now: names seen (colors / button / hole) with confidence
    look                 ag look_table, then cubes
    label                SIFT label of what the camera sees now (run ag look_wall first)
    tcp                  current gripper (TCP) xyz in the arm frame: use it to measure table_z
    state                current zone, holding, AMCL position
    zone <name|none>     set the current zone by hand
    holding <color|none> set the held cube by hand (to test place alone)
    world                print world.json
    scan                 run the full scan (saves world.json), then return home
    plan <instruction>   ask Gemini, print and check the plan, do not move
    run <instruction>    plan and execute
    q                    quit
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .llm import Mission, check_plan
from .world_state import COLORS


def handle(m: Mission, line: str) -> bool:
    parts = line.strip().split(maxsplit=1)
    if not parts:
        return True
    cmd, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else '')
    t0 = time.time()

    if cmd in ('q', 'quit', 'exit'):
        return False
    if cmd in ('h', 'help', '?'):
        print(__doc__)
    elif cmd in m.ACTIONS:
        m.run(cmd, arg)
    elif cmd == 'nav':
        name = arg.strip().lower()
        name = name if name in m.cfg['waypoints'] else m.world.resolve(name)
        if name is None:
            print(f'unknown waypoint {arg!r} (waypoints: {list(m.cfg["waypoints"])})')
        else:
            print(m.nav_to(name))
            m.current_zone = None             # Nav2 only, not at the table: goto will approach
    elif cmd == 'approach':
        print(m.base.approach_wall(smart=arg.strip() != 'straight'))
    elif cmd == 'square':
        print(m.base.square_up())
    elif cmd == 'center':
        print(m.base.center_sides())
    elif cmd == 'side':
        m.base.wait_sensors()
        for name, w in zip(('left', 'right'), m.base.side_walls()):
            print(f'  {name}: ' + ('not seen' if w is None else f'{w[0]:.3f} m, {w[1]:+.1f} deg (+ = turn left)'))
    elif cmd == 'back':
        print(m.base.back_up(float(arg) if arg else None))
    elif cmd == 'front':
        m.base.wait_sensors()
        print(f'closest point (raw angle deg, m): {m.base.closest_point()}')
        print(f'front dist: {m.base.front_dist()}  rear dist: {m.base.rear_dist()}')
    elif cmd == 'lidar':
        m.base.wait_sensors()
        sc = m.base.scan
        r = np.asarray(sc.ranges, dtype=float)
        a = np.degrees(sc.angle_min + np.arange(len(r)) * sc.angle_increment)
        ok = np.isfinite(r) & (r > sc.range_min) & (r < sc.range_max)
        print(f'  angle_min {np.degrees(sc.angle_min):.1f}  angle_max {np.degrees(sc.angle_max):.1f}  '
              f'inc {np.degrees(sc.angle_increment):.2f}  points {len(r)} valid {int(ok.sum())}  '
              f'range {sc.range_min:.2f}-{sc.range_max:.1f} m')
        for lo in range(-180, 180, 30):
            sel = ok & (((a - lo) % 360) < 30)
            near = f'{r[sel].min():.2f} m at {a[sel][np.argmin(r[sel])]:.0f} deg' if sel.any() else '--'
            print(f'  [{lo:4d}, {lo + 30:4d})  {near}')
        print(f'  front_angle_deg in config: {np.degrees(m.base.front_angle):.0f}')
    elif cmd == 'ag':
        print(m.run_ag(arg))
    elif cmd == 'open':
        m.gripper_open()
    elif cmd == 'close':
        m.gripper_close()
    elif cmd == 'grip':
        print(f'pulse {m.gripper_pulse()}, holds cube: {m.holds_cube()}')
    elif cmd in ('cubes', 'look'):
        if cmd == 'look':
            m.run_ag('look_table')
            m.base.spin(0.5)
        print(f'  {m.detector().seen() or "nothing seen"}')
    elif cmd == 'label':
        f = m.fresh_frame()
        lb, sc = m.labeler().label([f]) if f is not None else ('no image', {})
        print(f'  {lb}   inliers: {sorted(sc.items(), key=lambda kv: -kv[1])}')
    elif cmd == 'tcp':
        T = m.tcp()
        print(f'  tcp xyz {np.round(T[:3, 3], 4)}')
    elif cmd == 'state':
        print(f'zone={m.current_zone} holding={m.holding} map_xy={m.base.map_xy} near_home={m.base.near_home()}')
    elif cmd == 'zone':
        m.current_zone = None if arg in ('', 'none') else m.world.resolve(arg)
        print(f'zone={m.current_zone}')
    elif cmd == 'holding':
        m.holding = arg if arg in COLORS else None
        print(f'holding={m.holding}')
    elif cmd == 'world':
        print(m.world.summary())
    elif cmd == 'scan':
        from .scan import scan_all
        scan_all(m)
        print(m.return_home())
    elif cmd in ('plan', 'run'):
        plan = m.ask_plan(arg.strip('"'))
        if plan is None:
            print('no valid plan')
        else:
            print(json.dumps(plan))
            print('check:', check_plan(plan, m.world, m.cfg, m.current_zone, m.holding))
            if cmd == 'run':
                m.execute(plan)
    else:
        print(f'unknown command {cmd!r}, type h for help')
        return True
    print(f'  ({time.time() - t0:.1f} s)')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-nav', action='store_true', help='do not wait for Nav2')
    args = ap.parse_args()
    m = Mission(with_nav=not args.no_nav)
    print('Ready. Type h for help.')
    try:
        while True:
            try:
                line = input('> ')
            except EOFError:
                break
            try:
                if not handle(m, line):
                    break
            except KeyboardInterrupt:
                m.halt()                     # base stop + cancel Nav2 goal
                print('\n  stopped')
            except Exception as e:
                m.base.stop()
                print(f'  error: {type(e).__name__}: {e}')
    finally:
        m.shutdown()


if __name__ == '__main__':
    main()
