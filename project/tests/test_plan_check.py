"""Offline tests for the plan check and prompt (no ROS): python3 -m pytest tests -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from project.llm import build_prompt, check_plan, load_config  # noqa: E402
from project.world_state import World  # noqa: E402

CFG = load_config(os.path.join(os.path.dirname(__file__), '..', 'config', 'mission.yaml'))
W = World.from_dict({
    'bottom_left': {'label': 'horse', 'cubes': {'red': True}},
    'bottom_right': {'label': 'bird', 'cubes': {'blue': True}},
    'top_right': {'label': 'cow', 'cubes': {}},
})


def P(*steps):
    return [{'action': a, 'arg': g} for a, g in steps]


def test_move_and_button():
    plan = P(('goto', 'bottom_left'), ('pick', 'red'), ('goto', 'top_right'), ('place', ''),
             ('push_button', ''), ('return_home', ''))
    assert check_plan(plan, W, CFG) == (True, '')


def test_swap():
    plan = P(('goto', 'bottom_left'), ('pick', 'red'), ('goto', 'top_right'), ('place', ''),
             ('goto', 'bottom_right'), ('pick', 'blue'), ('goto', 'bottom_left'), ('place', ''),
             ('goto', 'top_right'), ('pick', 'red'), ('goto', 'bottom_right'), ('place', ''),
             ('return_home', ''))
    assert check_plan(plan, W, CFG)[0]
    assert not check_plan(P(('goto', 'bottom_left'), ('pick', 'red'), ('drop', '')), W, CFG)[0]
    assert check_plan(plan, W, CFG)[0]


def test_two_cubes_per_table():
    # short swap: park red next to blue, take blue back to the horse zone
    plan = P(('goto', 'bottom_left'), ('pick', 'red'), ('goto', 'bottom_right'), ('place', ''),
             ('pick', 'blue'), ('goto', 'bottom_left'), ('place', ''), ('return_home', ''))
    assert check_plan(plan, W, CFG) == (True, '')
    # a third cube on one table is refused
    w = World.from_dict({**W.to_dict(), 'top_right': {'label': 'cow', 'cubes': {'green': True}}})
    plan = P(('goto', 'bottom_left'), ('pick', 'red'), ('goto', 'bottom_right'), ('place', ''),
             ('goto', 'top_right'), ('pick', 'green'), ('goto', 'bottom_right'), ('place', ''),
             ('return_home', ''))
    ok, err = check_plan(plan, w, CFG)
    assert not ok and 'already has 2 cubes' in err


def test_stack():
    plan = P(('goto', 'bottom_left'), ('pick', 'red'), ('goto', 'bottom_right'), ('stack', ''),
             ('return_home', ''))
    assert check_plan(plan, W, CFG)[0]


def test_errors():
    assert not check_plan(P(('pick', 'red')), W, CFG)[0]                                  # no goto
    assert not check_plan(P(('goto', 'top_right'), ('pick', 'red')), W, CFG)[0]           # wrong zone
    assert not check_plan(P(('goto', 'bottom_left'), ('pick', 'red')), W, CFG)[0]         # ends holding
    assert not check_plan(P(('goto', 'top_right'), ('place', '')), W, CFG)[0]         # empty hand
    assert not check_plan(P(('goto', 'bottom_left'), ('pick', 'red'), ('goto', 'top_right'),
                            ('stack', '')), W, CFG)[0]                             # nothing to stack on
    assert not check_plan(P(('goto', 'horse')), W, CFG)[0]                                # label, not zone name
    assert not check_plan(P(('fly', '')), W, CFG)[0]


def test_world_roundtrip(tmp_path):
    p = str(tmp_path / 'w.json')
    W.save(p)
    w2 = World.load(p)
    assert w2.to_dict() == W.to_dict()
    assert w2.resolve('horse') == 'bottom_left'


def test_prompt_mentions_world():
    s = build_prompt(W, CFG, 'Switch the cubes.')
    assert 'bottom_left' in s and 'horse' in s and 'Switch the cubes.' in s


def test_grasp_pose_yaw_and_height():
    import math
    import numpy as np
    from project.pick import grasp_pose

    class M:
        cfg = {'pick': {'offset': [0.0, 0.0, 0.0], 'table_z': None}, 'arm': {'cube_size': 0.03}}

    # cube straight ahead, rotated 80 deg -> fingers should use the -10 deg edge (closest to radial 0)
    T = grasp_pose(M, np.array([0.2, 0.0, 0.01]), math.radians(80), 0.06)
    yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    assert abs(yaw - (-10)) < 1e-6
    assert abs(T[2, 3] - 0.07) < 1e-9
    assert T[2, 2] < -0.99                    # pointing down
    M.cfg['pick']['table_z'] = -0.10
    T = grasp_pose(M, np.array([0.2, 0.0, 0.5]), 0.0, -0.012)
    assert abs(T[2, 3] - (-0.10 + 0.03 - 0.012)) < 1e-9


def test_button_hole_from_scan():
    w = World.from_dict({**W.to_dict(), 'top_right': {'label': 'cow', 'cubes': {}, 'button': True}})
    cfg = {**CFG, 'button_zone': None, 'hole_zone': None}
    assert w.zone_with('button') == 'top_right' and w.zone_with('hole') is None
    assert not check_plan(P(('goto', 'bottom_right'), ('push_button', '')), w, cfg)[0]
    assert check_plan(P(('goto', 'top_right'), ('push_button', ''), ('return_home', '')), w, cfg)[0]
    assert 'The red button is in zone "top_right"' in build_prompt(w, cfg, 'x')
    assert World.from_dict(w.to_dict()).to_dict() == w.to_dict()
