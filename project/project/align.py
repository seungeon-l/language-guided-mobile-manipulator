"""Base moves from the LiDAR, for the working position in front of a zone.

side_walls():    line fit (RANSAC) to the zone's left and right walls: distance and angle of each.
square_up():     turn in place until the robot is parallel to the side walls (skipped if none seen).
center_sides():  slide sideways (mecanum) to the middle between the side walls (needs both).
approach_wall(): square_up, drive straight until the nearest point ahead = lidar.stop_dist
                 (only points in a robot-wide strip count), center_sides, then a blind
                 lidar.final_move straight ahead by odometry (the LiDAR is unreliable under ~20 cm).
                 short=True (scan only): square_up + drive to stop_dist, nothing after.
back_up():       reverse backup_dist fast, by odometry, before any Nav2 goal.

Only call these while Nav2 is idle (after goToPose finished), or the two fight.
Every move publishes a zero Twist on exit, even on Ctrl+C.
"""
from __future__ import annotations

import math
import time

import numpy as np


SCAN_TOPIC = '/scan_raw'        # /scan is filtered and drops the front and rear points
ODOM_TOPIC = '/odom'
CMD_VEL_TOPIC = '/controller/cmd_vel'
FRONT_HALF_WIDTH = 0.12         # m: front_dist only counts points within this of the centre line
HOME_RADIUS = 0.3               # m: Nav2 goals start with back_up unless this close to home (0, 0)
SPEED, SLOW_SPEED = 0.15, 0.06  # m/s: speed = 1.0 * remaining distance, clipped to [SLOW, SPEED]
MAX_TRAVEL, TIMEOUT_S = 0.80, 12.0
BACKUP_DIST, BACKUP_SPEED, REAR_STOP = 0.25, 0.20, 0.15
HEADING_KP = 1.5                # rad/s per rad: keeps the odom heading while approach_wall drives

# side walls: square_up and center_sides
SIDE_MAX_RANGE = 0.8            # m: side wall points farther than this are ignored
MIN_POINTS = 12                 # fewer points on the line -> wall not seen
SQUARE_TOL_DEG = 5.0            # parallel enough
CENTER_TOL = 0.01               # m: centred enough
TURN_SPEED, TURN_MIN = 0.5, 0.12  # rad/s: max and min in-place turn rate
WALL_ANGLE_SIGN = +1            # flip to -1 if `square` / `center` move the wrong way (LiDAR mirrored)


def fit_side(rel, r, front: float | None = None):
    """(distance m, err rad) of a wall running along the robot, or None. Turning by +err makes it parallel.

    rel, r: LiDAR angles (rel. to the front) and ranges. Points within 4 cm of `front` (the table
    ahead) are dropped so the table edge cannot win the fit.
    """
    rel, r = np.asarray(rel, float), np.asarray(r, float)
    pts = np.c_[r * np.cos(rel), r * np.sin(rel)][r < SIDE_MAX_RANGE]
    if front is not None:
        pts = pts[pts[:, 0] < front - 0.04]
    if len(pts) < MIN_POINTS:
        return None
    rng = np.random.default_rng(0)
    best = np.zeros(len(pts), bool)
    for _ in range(80):                                 # RANSAC: line through 2 random points
        a, b = pts[rng.choice(len(pts), 2, replace=False)]
        n = np.array([a[1] - b[1], b[0] - a[0]])
        if np.hypot(*n) < 0.03:
            continue
        inl = np.abs((pts - a) @ n / np.hypot(*n)) < 0.015
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < MIN_POINTS:
        return None
    q = pts[best]
    c = q.mean(axis=0)
    dx, dy = np.linalg.svd(q - c)[2][0]                 # least-squares direction of the inliers
    err = math.atan(dy / dx) if abs(dx) > 1e-9 else math.pi / 2
    if abs(err) > math.radians(20):                     # not along the robot: not a side wall
        return None
    return float(abs(c @ np.array([-dy, dx]))), err


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class Base:
    def __init__(self, node, cfg: dict, log=print):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import LaserScan
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data

        self.rclpy, self.Twist, self.node, self.log = rclpy, Twist, node, log
        self.front_angle = math.radians(cfg['lidar']['front_angle_deg'])
        self.stop_dist = float(cfg['lidar']['stop_dist'])
        self.final_move = float(cfg['lidar'].get('final_move', 0.0))
        self.scan = None
        self.scan_time = 0.0
        self.odom_xy = None
        self.odom_yaw = 0.0
        node.create_subscription(LaserScan, SCAN_TOPIC, self._scan_cb, qos_profile_sensor_data)
        node.create_subscription(Odometry, ODOM_TOPIC, self._odom_cb, 10)
        self.map_xy = None                   # from AMCL; None until the initial pose is set
        node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self._amcl_cb,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub = node.create_publisher(Twist, CMD_VEL_TOPIC, 1)

    # ------------------------------------------------------------ callbacks
    def _scan_cb(self, msg):
        self.scan = msg
        self.scan_time = time.time()

    def _odom_cb(self, msg):
        p = msg.pose.pose.position
        self.odom_xy = (p.x, p.y)
        q = msg.pose.pose.orientation
        self.odom_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def _amcl_cb(self, msg):
        p = msg.pose.pose.position
        self.map_xy = (p.x, p.y)

    def near_home(self) -> bool:
        """True if AMCL puts the robot within HOME_RADIUS of (0, 0), or there is no pose yet (just started)."""
        self.spin(0.2)
        return self.map_xy is None or math.hypot(*self.map_xy) < HOME_RADIUS

    def spin(self, sec: float = 0.0):
        end = time.time() + sec
        while True:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
            if time.time() >= end:
                break

    def wait_sensors(self, timeout: float = 3.0) -> bool:
        """Throw away old messages (queued while Nav2 was driving) and wait for fresh ones."""
        self.spin(0.3)                       # drain the subscription queues
        self.scan, self.odom_xy = None, None
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.spin(0.05)
            if self.scan is not None and self.odom_xy is not None:
                return True
        self.log(f'[base] no scan or odom (scan={self.scan is not None}, odom={self.odom_xy is not None})')
        return False

    # ------------------------------------------------------------ LiDAR
    def sector(self, center_deg: float, half_deg: float):
        """(angles relative to the robot's front, ranges) for points within +-half_deg of center."""
        s = self.scan
        if s is None:
            return np.array([]), np.array([])
        r = np.asarray(s.ranges, dtype=float)
        a = s.angle_min + np.arange(len(r)) * s.angle_increment
        rel = np.array([_wrap(x - self.front_angle) for x in a])
        d = np.abs([_wrap(x - math.radians(center_deg)) for x in rel])
        ok = (d <= math.radians(half_deg)) & np.isfinite(r) & (r > max(s.range_min, 0.02)) & (r < s.range_max)
        return rel[ok], r[ok]

    def front_dist(self) -> float | None:
        """Distance straight ahead (x) to the nearest point in a robot-wide strip; side walls are outside it."""
        rel, r = self.sector(0.0, 80.0)
        x, y = r * np.cos(rel), r * np.sin(rel)
        ahead = x[(x > 0) & (np.abs(y) < FRONT_HALF_WIDTH)]
        return float(ahead.min()) if ahead.size else None

    def rear_dist(self) -> float | None:
        _, r = self.sector(180.0, 30.0)
        if r.size == 0:
            return None
        return float(np.sort(r)[min(2, r.size - 1)])

    def closest_point(self):
        """(angle in deg in the raw LiDAR frame, range) of the closest point: to find front_angle_deg."""
        s = self.scan
        if s is None:
            return None
        r = np.asarray(s.ranges, dtype=float)
        r[~np.isfinite(r) | (r < max(s.range_min, 0.02))] = np.inf
        i = int(np.argmin(r))
        return math.degrees(s.angle_min + i * s.angle_increment), float(r[i])

    # ------------------------------------------------------------ motion
    def stop(self):
        self.pub.publish(self.Twist())

    def _drive(self, vx: float = 0.0, wz: float = 0.0):
        m = self.Twist()
        m.linear.x, m.angular.z = float(vx), float(wz)
        self.pub.publish(m)

    def _scan_stale(self) -> bool:
        return time.time() - self.scan_time > 0.3

    def _fresh_scan(self, timeout: float = 1.0) -> bool:
        t = self.scan_time
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.spin(0.02)
            if self.scan_time > t:
                return True
        return False

    def side_walls(self, n_scans: int = 3):
        """(left, right): each (distance m, err deg) or None, median over a few fresh scans."""
        fits = {+1: [], -1: []}
        for _ in range(n_scans):
            if not self._fresh_scan():
                break
            front = self.front_dist()
            for side in fits:
                f = fit_side(*self.sector(90.0 * side * WALL_ANGLE_SIGN, 70.0), front)
                if f is not None:
                    fits[side].append((f[0], math.degrees(f[1]) * WALL_ANGLE_SIGN))
        med = lambda v: tuple(np.median(v, axis=0)) if v else None  # noqa: E731
        return med(fits[+1]), med(fits[-1])

    def turn(self, angle: float, timeout: float = 6.0) -> tuple[bool, str]:
        """Turn in place by `angle` rad (+ = counter-clockwise), by odometry yaw."""
        self.spin(0.05)
        goal = _wrap(self.odom_yaw + angle)
        t0 = time.time()
        try:
            while True:
                self.spin(0.0)
                e = _wrap(goal - self.odom_yaw)
                if abs(e) < math.radians(0.5):
                    return True, ''
                if time.time() - t0 > timeout:
                    return False, f'turn timeout, {math.degrees(e):.1f} deg left'
                self._drive(wz=math.copysign(min(TURN_SPEED, max(TURN_MIN, 2.0 * abs(e))), e))
                time.sleep(0.02)
        finally:
            self.stop()
            self.spin(0.3)                   # let the robot settle before the next scan

    def square_up(self, tries: int = 2) -> tuple[bool, str]:
        """Turn until parallel to the side walls (mean angle of the ones seen). No side wall: skip."""
        if not self.wait_sensors():
            return False, 'no LiDAR/odom'
        for _ in range(tries):
            walls = [w for w in self.side_walls() if w is not None]
            if not walls:
                return False, 'no side wall seen, not squaring'
            err = float(np.mean([e for _, e in walls]))
            self.log(f'[align] {err:+.1f} deg from parallel ({len(walls)} side walls)')
            if abs(err) <= SQUARE_TOL_DEG:
                return True, ''
            ok, why = self.turn(math.radians(err))
            if not ok:
                return False, why
        return False, f'still {err:+.1f} deg off after {tries} turns'

    def center_sides(self, tries: int = 2) -> tuple[bool, str]:
        """Slide sideways to the middle between the side walls. Needs both walls."""
        if not self.wait_sensors():
            return False, 'no LiDAR/odom'
        for _ in range(tries):
            left, right = self.side_walls()
            if left is None or right is None:
                return False, f'need both side walls (left {left}, right {right})'
            shift = (left[0] - right[0]) / 2                # + = move left
            self.log(f'[align] left {left[0]:.3f} m, right {right[0]:.3f} m, shift {shift:+.3f} m')
            if abs(shift) <= CENTER_TOL:
                return True, ''
            ok, why = self.nudge(dy=shift)
            if not ok:
                return False, why
        return True, ''

    def approach_wall(self, smart: bool = True, short: bool = False) -> tuple[bool, str]:
        """square_up, drive to stop_dist, center_sides, final_move. smart=False: drive + final_move.
        short=True (scan): square_up + drive to stop_dist only, no center_sides and no final_move.

        A failed square_up / center_sides only logs: the robot still approaches. Returns (ok, reason).
        """
        if short:
            steps = [self.square_up, self._drive_to_wall]
        else:
            steps = [self.square_up, self._drive_to_wall, self.center_sides] if smart else [self._drive_to_wall]
        for step in steps:
            ok, why = step()
            if step == self._drive_to_wall and not ok:
                return False, why
            if not ok:
                self.log(f'[align] {step.__name__} skipped: {why}')
        if short:
            return True, ''
        return self.nudge(dx=self.final_move)        # blind: the LiDAR can't see the table this close

    def finish_approach(self) -> tuple[bool, str]:
        """The rest of approach_wall after a short one: center_sides (failure only logs), final_move."""
        ok, why = self.center_sides()
        if not ok:
            self.log(f'[align] center_sides skipped: {why}')
        return self.nudge(dx=self.final_move)

    def _drive_to_wall(self) -> tuple[bool, str]:
        if not self.wait_sensors():
            return False, 'no LiDAR/odom'
        target = self.stop_dist
        start = self.odom_xy
        yaw0 = self.odom_yaw
        t0 = time.time()
        misses = 0
        try:
            while True:
                self.spin(0.0)
                d = self.front_dist()
                if self._scan_stale():
                    return False, 'LiDAR scan stale'
                if d is None:                    # one empty scan is not enough to give up
                    self.stop()
                    misses += 1
                    if misses > 30:
                        return False, 'nothing ahead in the LiDAR front sector'
                    time.sleep(0.03)
                    continue
                misses = 0
                if d <= target:
                    self.log(f'[align] front {d:.3f} m (target {target:.3f})')
                    return True, ''
                if time.time() - t0 > TIMEOUT_S:
                    return False, f'timeout, front {d:.3f} m'
                if math.dist(start, self.odom_xy) > MAX_TRAVEL:
                    return False, f'drove {MAX_TRAVEL} m, front still reads {d:.3f} m'
                v = min(SPEED, max(SLOW_SPEED, 1.0 * (d - target)))
                self._drive(vx=v, wz=HEADING_KP * _wrap(yaw0 - self.odom_yaw))
                time.sleep(0.03)
        finally:
            self.stop()
            self.spin(0.2)

    def nudge(self, dx: float = 0.0, dy: float = 0.0, speed: float = 0.05) -> tuple[bool, str]:
        """Small straight move in the robot frame (mecanum: dy = sideways, + = left), by odometry."""
        dist = math.hypot(dx, dy)
        if dist < 0.005:
            return True, ''
        if not self.wait_sensors():
            return False, 'no LiDAR/odom'
        vx, vy = speed * dx / dist, speed * dy / dist
        start = self.odom_xy
        t0 = time.time()
        try:
            while math.dist(start, self.odom_xy) < dist:
                if time.time() - t0 > dist / speed + 2.0:
                    return False, 'nudge timeout'
                m = self.Twist()
                m.linear.x, m.linear.y = vx, vy
                self.pub.publish(m)
                self.spin(0.02)
            return True, ''
        finally:
            self.stop()
            self.spin(0.3)

    def back_up(self, dist: float | None = None) -> tuple[bool, str]:
        """Reverse `dist` m fast, by odometry, with a 0.2 s ramp. Stops if the rear is blocked."""
        dist = BACKUP_DIST if dist is None else dist
        if not self.wait_sensors():
            return False, 'no LiDAR/odom'
        vmax, ramp = BACKUP_SPEED, 0.2
        start = self.odom_xy
        t0 = time.time()
        try:
            while True:
                self.spin(0.0)
                done = math.dist(start, self.odom_xy)
                if done >= dist:
                    return True, ''
                rear = self.rear_dist()
                if rear is not None and rear < REAR_STOP:
                    return False, f'rear blocked at {rear:.2f} m after {done:.2f} m'
                if time.time() - t0 > dist / vmax + 2.0:
                    return False, f'back_up timeout after {done:.2f} m'
                t = time.time() - t0
                v = vmax * min(1.0, t / ramp, max((dist - done) / (vmax * ramp), 0.25))
                self._drive(vx=-v)
                time.sleep(0.02)
        finally:
            self.stop()
            self.spin(0.15)
