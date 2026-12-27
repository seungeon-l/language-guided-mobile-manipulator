"""Cube detection with the YOLO pose model, and the pick / stack motions.

Detection: best.pt has one class per color and 4 keypoints = the corners of the cube's top
face. For each detection we solvePnP the 3 cm square (like an ArUco marker), then move it to
the arm base frame with forward_kinematics(q, 'cam'), exactly as GraspingNode.get_block_pose
does for markers. Averaged over a few frames.

pick(color):  look_table -> detect -> hover above the cube with the wrist turned to the cube's
              yaw -> go down -> close -> lift -> carry. If IK fails, nudge the base sideways
              (or back) and detect again.
place_on_cube: look_table -> detect any cube except the held one -> hover -> down to one cube
              higher -> open -> lift.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .world_state import COLORS, THINGS

RX180 = np.diag([1.0, -1.0, -1.0])
MIN_CONF = 0.5
FRAMES = 3            # average each detection over this many frames
HOVER = 0.06          # TCP height above the cube's top face before going down (m)
GRASP_DZ = -0.012     # TCP relative to the cube's top face when closing (as GraspingNode)
STACK_CLEARANCE = 0.008
NUDGES = 2            # base moves allowed when the cube is out of reach
MAX_ABS_Y = 0.08      # nudge sideways if the cube is further than this to the side
COMFORT_X = 0.18      # back up if the cube is closer than this


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _Rz(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class CubeDetector:
    """YOLO pose model, run in this process on a fresh frame (not the /cube_pose topic)."""

    def __init__(self, m):
        from ultralytics import YOLO
        self.m = m
        self.model = YOLO(m.cfg['pick']['yolo_model'])
        self.conf = MIN_CONF
        names = self.model.names                       # {class id: name}, names contain the color
        self.color_of = {}
        for i, n in names.items():
            n = str(n).lower()
            if any(t in n for t in THINGS):            # 'red button' is not a red cube
                continue
            c = next((c for c in COLORS if c in n), None)
            if c:
                self.color_of[int(i)] = c
        m.log(f'[yolo] classes {dict(names)} -> colors {self.color_of}')
        h = float(m.cfg['arm']['cube_size']) / 2.0
        self.obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float32)

    def detect_once(self, bgr) -> list:
        """[(color, conf, 4x4 top-face pose in the arm base frame)] for one image."""
        import cv2
        res = self.model(bgr, verbose=False)
        if not res or res[0].boxes is None or res[0].keypoints is None:
            return []
        r = res[0]
        K = self.m.arm.marker_detector.camera_intrinsic
        D = self.m.arm.marker_detector.dist_coeffs
        T_cam = np.array(self.m.fk(self.m.arm.get_joint_positions(), target='cam'))
        out = []
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        kps = r.keypoints.xy.cpu().numpy()
        for c, cf, kp in zip(cls, conf, kps):
            color = self.color_of.get(int(c))
            if color is None or cf < self.conf or len(kp) < 4 or np.any(kp[:4] <= 0):
                continue
            ok, rvec, tvec = cv2.solvePnP(self.obj, kp[:4].astype(np.float32), K, D,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            T = np.eye(4)
            T[:3, :3], _ = cv2.Rodrigues(rvec)
            T[:3, 3] = tvec.flatten()
            out.append((color, float(cf), T_cam @ T))
        return out

    def seen(self, frames: int = FRAMES) -> dict:
        """{class name: best conf} seen (box only, no keypoints needed): colors plus 'button' / 'hole'.

        Counted if seen with conf >= MIN_CONF in at least half of the frames."""
        count, best, n = {}, {}, 0
        for _ in range(frames):
            bgr = self.m.fresh_frame()
            if bgr is None:
                continue
            n += 1
            res = self.model(bgr, verbose=False)
            if not res or res[0].boxes is None:
                continue
            names = set()
            for c, cf in zip(res[0].boxes.cls.cpu().numpy().astype(int), res[0].boxes.conf.cpu().numpy()):
                name = str(self.model.names[int(c)]).lower()
                name = next((t for t in THINGS if t in name), None) or self.color_of.get(int(c))
                if name and cf >= self.conf:
                    names.add(name)
                    best[name] = max(best.get(name, 0.0), float(cf))
            for name in names:
                count[name] = count.get(name, 0) + 1
        return {k: best[k] for k, v in count.items() if 2 * v >= n}

    def detect(self, frames: int = FRAMES) -> dict:
        """{color: dict(xyz, yaw, n)} averaged over frames; best-confidence cube per color.

        yaw = the cube's edge direction in the arm frame, folded into [-45, 45) deg.
        """
        acc = {}
        for _ in range(frames):
            bgr = self.m.fresh_frame()
            if bgr is None:
                continue
            best = {}
            for color, cf, T in self.detect_once(bgr):
                if color not in best or cf > best[color][0]:
                    best[color] = (cf, T)
            for color, (cf, T) in best.items():
                yaw = math.atan2(T[1, 0], T[0, 0])
                a = acc.setdefault(color, {'xyz': [], 'c4': []})
                a['xyz'].append(T[:3, 3])
                a['c4'].append((math.cos(4 * yaw), math.sin(4 * yaw)))   # 90 deg symmetry
        out = {}
        for color, a in acc.items():
            c4 = np.mean(a['c4'], axis=0)
            out[color] = {'xyz': np.mean(a['xyz'], axis=0),
                          'yaw': math.atan2(c4[1], c4[0]) / 4.0,
                          'n': len(a['xyz'])}
        return out


# ------------------------------------------------------------------ motion helpers

def grasp_pose(m, xyz, cube_yaw: float, dz: float) -> np.ndarray:
    """Top-down TCP pose over the cube's top-face centre, dz above it, fingers along a cube edge.

    Of the 4 equivalent edge directions (every 90 deg) take the one closest to the radial
    direction atan2(y, x), which the 5-DoF arm reaches most easily.
    """
    p = m.cfg['pick']
    radial = math.atan2(xyz[1], xyz[0])
    yaw = min((cube_yaw + k * math.pi / 2 for k in range(-2, 3)),
              key=lambda a: abs(_wrap(a - radial)))
    T = np.eye(4)
    T[:3, :3] = _Rz(yaw) @ RX180
    T[:3, 3] = xyz
    T[0, 3] += p['offset'][0]
    T[1, 3] += p['offset'][1]
    T[2, 3] += p['offset'][2] + dz
    if p.get('table_z') is not None:        # trust the measured table height over PnP depth
        T[2, 3] = p['table_z'] + m.cfg['arm']['cube_size'] + p['offset'][2] + dz
    return T


def move_tcp(m, T, duration: float = 1.5) -> bool:
    res = m.ik(m.arm.get_joint_positions(), T)
    if res is None or res['pos_error'] > m.arm.ik_pos_error_threshold:
        err = None if res is None else round(float(res['pos_error']), 4)
        m.log(f'[arm] IK failed for {np.round(T[:3, 3], 3)} (error {err})')
        return False
    m.arm.set_joint_positions(res['sol'], duration=duration)
    time.sleep(duration + 0.2)
    return True


def _look(m) -> dict:
    m.run_ag('look_table')
    m.base.spin(0.5)
    return m.detector().detect()


def _nudge_for(m, xyz) -> bool:
    """Move the base so the cube comes closer to the arm's comfortable spot. False = can't help."""
    dy = float(xyz[1]) if abs(xyz[1]) > MAX_ABS_Y else 0.0
    dx = float(xyz[0]) - COMFORT_X if xyz[0] < COMFORT_X - 0.03 else 0.0   # only backwards
    if dx == 0.0 and dy == 0.0:
        return False
    m.log(f'[pick] nudging base dx={dx:+.3f} dy={dy:+.3f}')
    m.run_ag('carry')
    ok, why = m.base.nudge(dx=dx, dy=dy)
    if not ok:
        m.log(f'[pick] nudge: {why}')
    return ok


# ------------------------------------------------------------------ actions

def pick(m, color: str) -> tuple[bool, str]:
    for attempt in range(NUDGES + 1):
        cubes = _look(m)
        if color not in cubes:
            return False, f'no {color} cube seen (saw {sorted(cubes) or "none"})'
        c = cubes[color]
        m.log(f'[pick] {color} at {np.round(c["xyz"], 3)} yaw {math.degrees(c["yaw"]):+.0f} deg '
              f'({c["n"]} frames)')
        m.gripper_open()
        if move_tcp(m, grasp_pose(m, c['xyz'], c['yaw'], HOVER)):
            break
        if attempt == NUDGES or not _nudge_for(m, c['xyz']):
            m.run_ag('carry')
            return False, 'cube out of reach'
    if not move_tcp(m, grasp_pose(m, c['xyz'], c['yaw'], GRASP_DZ), duration=1.0):
        m.run_ag('carry')
        return False, 'IK failed at grasp height'
    m.gripper_close()
    move_tcp(m, grasp_pose(m, c['xyz'], c['yaw'], HOVER), duration=1.0)
    return True, ''


def place_on_cube(m, holding: str | None) -> tuple[bool, str]:
    cubes = {k: v for k, v in _look(m).items() if k != holding}
    if not cubes:
        return False, 'no other cube seen to stack on'
    color, c = min(cubes.items(), key=lambda kv: abs(kv[1]['xyz'][1]))
    m.log(f'[stack] on {color} at {np.round(c["xyz"], 3)}')
    up = m.cfg['arm']['cube_size'] + STACK_CLEARANCE
    if not move_tcp(m, grasp_pose(m, c['xyz'], c['yaw'], up + HOVER)):
        return False, 'IK failed above the bottom cube'
    if not move_tcp(m, grasp_pose(m, c['xyz'], c['yaw'], up + GRASP_DZ), duration=1.0):
        return False, 'IK failed at release height'
    m.gripper_open()
    move_tcp(m, grasp_pose(m, c['xyz'], c['yaw'], up + HOVER), duration=1.0)
    return True, ''
