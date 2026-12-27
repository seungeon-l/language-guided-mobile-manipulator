"""Mission: Gemini plans a list of actions from the instruction, then we run them.

A fixed prompt plus the scanned world state goes to Gemini, which returns the plan as JSON.
check_plan() replays it symbolically and sends any error back before the robot moves.

    export API_KEY=...
    ros2 launch navigation navigation.launch.py map:=map_final      # other terminal
    ros2 run project llm "Place the cube in the horse zone into the bird zone."
    ros2 run project llm --noscan "..."      # use the saved world.json instead of scanning
    ros2 run project llm --plan-only --noscan "..."   # print the plan, don't move at all
    ros2 run project llm --voice             # scan, then wait for the instruction from stt/stt_gui.py

The zones are scanned on every run unless --noscan is given. Gemini gets PLAN_TRIES (3) tries
to produce a plan that passes check_plan. The robot goes home at the end: execute() does it
after running a plan, and main() does it when the robot left home but no plan ran (no valid
plan, Gemini error, --plan-only). Ctrl+C stops the robot where it is and quits, without going home.

Actions (ACTIONS dict, also used by try_action.py):
    goto <zone>         Nav2 to the zone, then drive straight to stop_dist from the table
    pick <color>        red | green | blue (pick_cube.d6a; the color is for the plan and world state;
                        a failed pick is retried once with pick_cube_close1.d6a)
    place               put the held cube on the table, off-center (place_zone.d6a); a table holds 2 cubes
    stack               put the held cube on the cube in this zone (stack.d6a)
    insert_in_hole
    push_button
    return_home
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import yaml

from .world_state import COLORS, World

MANIP_DIR = os.environ.get('MANIP_DIR', '/home/ubuntu/ros2_ws/src/manipulation_experiment')
ACTION_GROUP_DIR = os.environ.get('ACTION_GROUP_DIR', '/home/ubuntu/software/arm_pc/ActionGroups')

ACTION_ARGS = {
    'goto': 'zone',
    'pick': COLORS,
    'place': None,
    'stack': None,
    'insert_in_hole': None,
    'push_button': None,
    'return_home': None,
}

PLAN_TRIES = 3                              # Gemini plans checked by check_plan before giving up
MAX_CUBES_PER_ZONE = 2                      # place_zone.d6a puts the cube off-center, so a table fits two

VOICE_TOPIC = '/keyboard_teleop/key'        # stt/stt_gui.py publishes "run_mission <text>" here
STATUS_TOPIC = '/mission_manager/status'    # stt/stt_gui.py shows this in its status box
VOICE_PREFIX = 'run_mission'


# =============================================================== config

def load_config(path: str | None = None) -> dict:
    if path is None:
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'mission.yaml')
        path = here if os.path.isfile(here) else None
        if path is None:
            from ament_index_python.packages import get_package_share_directory
            path = os.path.join(get_package_share_directory('project'), 'config', 'mission.yaml')
    with open(path) as f:
        return yaml.safe_load(f)


# =============================================================== plan check (no ROS)

def zone_of(thing: str, world: World, cfg: dict) -> str | None:
    """Button / hole zone: mission.yaml's button_zone / hole_zone if set, else what the scan saw."""
    return cfg.get(f'{thing}_zone') or world.zone_with(thing)


def check_plan(plan: list, world: World, cfg: dict, zone: str | None = None,
               holding: str | None = None) -> tuple[bool, str]:
    """Replay the plan symbolically. Returns (ok, error for Gemini)."""
    cubes = {n: set(z.colors()) for n, z in world.zones.items()}
    if not plan:
        return False, 'the plan is empty'
    for i, step in enumerate(plan, 1):
        a, arg = step.get('action'), (step.get('arg') or '').strip().lower()
        where = f'step {i} ({a} {arg})'.strip()
        if a not in ACTION_ARGS:
            return False, f'{where}: unknown action'
        if a == 'return_home':
            if i != len(plan):
                return False, f'{where}: return_home must be the last step'
            if holding:
                return False, f'{where}: still holding the {holding} cube'
            return True, ''
        if a == 'goto':
            if arg not in world.zones:
                return False, f'{where}: zone must be one of {list(world.zones)}'
            zone = arg
            continue
        if zone is None:
            return False, f'{where}: goto a zone first'
        if a == 'pick':
            if arg not in COLORS:
                return False, f'{where}: color must be one of {COLORS}'
            if holding:
                return False, f'{where}: gripper already holds the {holding} cube'
            if arg not in cubes[zone]:
                return False, f'{where}: no {arg} cube in zone {zone} (it has {sorted(cubes[zone]) or "none"})'
            cubes[zone].discard(arg)
            holding = arg
        elif a in ('place', 'stack'):
            if not holding:
                return False, f'{where}: gripper is empty'
            if a == 'stack' and not cubes[zone]:
                return False, f'{where}: no cube in zone {zone} to stack on'
            if a == 'place' and len(cubes[zone]) >= MAX_CUBES_PER_ZONE:
                return False, (f'{where}: zone {zone} already has {MAX_CUBES_PER_ZONE} cubes '
                               f'({sorted(cubes[zone])}); a table holds at most {MAX_CUBES_PER_ZONE}')
            cubes[zone].add(holding)
            holding = None
        elif a == 'insert_in_hole':
            if not holding:
                return False, f'{where}: gripper is empty'
            hz = zone_of('hole', world, cfg)
            if hz and zone != hz:
                return False, f'{where}: the hole is in zone {hz}'
            holding = None
        elif a == 'push_button':
            if holding:
                return False, f'{where}: put the {holding} cube down before pushing the button'
            bz = zone_of('button', world, cfg)
            if bz and zone != bz:
                return False, f'{where}: the button is in zone {bz}'
    if holding:
        return False, f'plan ends holding the {holding} cube'
    return True, ''  # return_home is appended by the runner if missing


# =============================================================== prompt

ENV = ('Environment: a mobile robot with a 5-DoF arm and a gripper works in a room with three '
       'zones. Each zone has a picture on the wall and a table. Cubes are red, green or blue.')
RULES = """Actions (exactly these, one argument each, "" when there is none):
- goto <zone name>: drive to a zone. Required before acting in a zone.
- pick <red|green|blue>: pick that cube in the current zone. Gripper must be empty.
- place "": put the held cube down on the table of the current zone, beside the cube already there if any.
- stack "": put the held cube on top of the cube in the current zone.
- insert_in_hole "": put the held cube into the hole in the current zone.
- push_button "": push the red button in the current zone. Gripper must be empty.
- return_home "": always the last step.
Rules: one cube in the gripper at a time. A table holds at most two cubes, so you may place a cube in a zone
that already has one. To swap two cubes: pick the first, place it in the second cube's zone, pick the second
cube there, and place it in the first cube's zone. Refer to zones by their zone name, not by the picture."""
EXAMPLES = """Examples (world: zone "A" image horse cubes red; zone "B" image bird cubes blue; zone "C" image cow cubes none):
"Place the cube in the horse zone into the cow zone, then push the red button." ->
[{"action":"goto","arg":"A"},{"action":"pick","arg":"red"},{"action":"goto","arg":"C"},{"action":"place","arg":""},{"action":"push_button","arg":""},{"action":"return_home","arg":""}]
"Switch the cube in the bird zone and the cube in the horse zone." ->
[{"action":"goto","arg":"A"},{"action":"pick","arg":"red"},{"action":"goto","arg":"B"},{"action":"place","arg":""},{"action":"pick","arg":"blue"},{"action":"goto","arg":"A"},{"action":"place","arg":""},{"action":"return_home","arg":""}]
"Move the cube in the horse zone to the bird zone." ->
[{"action":"goto","arg":"A"},{"action":"pick","arg":"red"},{"action":"goto","arg":"B"},{"action":"place","arg":""},{"action":"return_home","arg":""}]
"Stack the red cube onto the blue cube in the bird zone." ->
[{"action":"goto","arg":"A"},{"action":"pick","arg":"red"},{"action":"goto","arg":"B"},{"action":"stack","arg":""},{"action":"return_home","arg":""}]"""

PLAN_SCHEMA = {
    'type': 'ARRAY',
    'items': {
        'type': 'OBJECT',
        'properties': {
            'action': {'type': 'STRING', 'enum': list(ACTION_ARGS)},
            'arg': {'type': 'STRING'},
        },
        'required': ['action', 'arg'],
        'property_ordering': ['action', 'arg'],
    },
}


def build_prompt(world: World, cfg: dict, instruction: str, error: str = '', last_plan=None) -> str:
    extra = []
    if zone_of('button', world, cfg):
        extra.append(f'The red button is in zone "{zone_of("button", world, cfg)}".')
    if zone_of('hole', world, cfg):
        extra.append(f'The hole is in zone "{zone_of("hole", world, cfg)}".')
    parts = [ENV, 'World now:\n' + world.summary(), *extra, RULES, EXAMPLES,
             f'Instruction: "{instruction}"']
    if error:
        parts.append(f'Your previous plan {json.dumps(last_plan)} was rejected: {error}. Fix it.')
    parts.append('Return only the JSON list of steps.')
    return '\n\n'.join(parts)


# =============================================================== robot + actions

class Mission:
    """Arm (GraspingNode), base (align.Base), Nav2 and Gemini, plus the seven actions."""

    def __init__(self, cfg: dict | None = None, with_nav: bool = True, log=print):
        self.cfg = cfg or load_config()
        self.log = log
        self.world = World.load() or World.empty(self.cfg['zones'])
        self.current_zone = None
        self.short_goto = False             # at current_zone after the scan's short goto (no centring yet)
        self.holding = None
        self._gemini = None
        self._detector = None
        self._labeler = None

        import rclpy
        self.rclpy = rclpy
        if MANIP_DIR not in sys.path:
            sys.path.append(MANIP_DIR)
        from manipulation.grasping import GraspingNode
        from manipulation.kinematics import forward_kinematics, inverse_kinematics
        self.fk, self.ik = forward_kinematics, inverse_kinematics
        cwd = os.getcwd()
        os.chdir(MANIP_DIR)             # MarkerDetector loads its calibration relative to cwd
        try:
            self.arm = GraspingNode('project_arm')     # calls rclpy.init()
        finally:
            os.chdir(cwd)
        self.arm.ik_pos_error_threshold = float(self.cfg['arm']['ik_error_threshold'])

        from .align import Base
        self.base = Base(self.arm, self.cfg, log)

        self.nav = None
        if with_nav:
            from nav2_simple_commander.robot_navigator import BasicNavigator
            self.nav = BasicNavigator(node_name='project_navigator')
            self.nav.waitUntilNav2Active(localizer='amcl')

        self.ACTIONS = {
            'goto': self.goto,
            'pick': self.pick,
            'pick_close1': lambda arg='': self.pick(arg, ag='pick_cube_close1'),   # retry of pick only
            'place': lambda arg=None: self.place(),
            'stack': lambda arg=None: self.stack(),
            'insert_in_hole': lambda arg=None: self.insert_in_hole(),
            'push_button': lambda arg=None: self.push_button(),
            'return_home': lambda arg=None: self.return_home(),
        }

    # ------------------------------------------------------------ helpers
    def run(self, action: str, arg: str = '') -> tuple[bool, str]:
        if action not in self.ACTIONS:
            return False, f'unknown action {action}'
        t0 = time.time()
        try:
            res = self.ACTIONS[action](arg)
        except Exception as e:
            self.base.stop()
            res = (False, f'{type(e).__name__}: {e}')
        ok, why = res if isinstance(res, tuple) else (bool(res), '')
        self.log(f'[{"ok" if ok else "FAIL"}] {action} {arg or ""} ({time.time() - t0:.1f} s) {why}')
        return ok, why

    def run_ag(self, key: str) -> bool:
        name = self.cfg['action_groups'].get(key, key)
        if not os.path.isfile(os.path.join(ACTION_GROUP_DIR, name + '.d6a')):
            self.log(f'[arm] missing action group {name}.d6a')
            return False
        self.arm.controller.run_action(name)
        time.sleep(0.3)
        return True

    def carry(self):
        if not self.run_ag('carry'):
            self.arm.set_joint_positions(self.arm.home_position, duration=1.5)
            time.sleep(1.8)

    def gripper_open(self):
        self.arm.gripper_open(duration=0.5)
        time.sleep(0.5)

    def gripper_close(self):
        self.arm.gripper_close(duration=0.8)
        time.sleep(0.9)

    def gripper_pulse(self) -> int | None:
        from ros_robot_controller_msgs.msg import GetBusServoCmd
        from ros_robot_controller_msgs.srv import GetBusServoState
        req = GetBusServoState.Request()
        cmd = GetBusServoCmd()
        cmd.id = 10                     # gripper servo
        cmd.get_position = 1
        req.cmd.append(cmd)
        fut = self.arm.servo_client.call_async(req)
        self.rclpy.spin_until_future_complete(self.arm, fut, timeout_sec=1.0)
        try:
            return int(fut.result().state[0].position[0])
        except Exception:
            return None

    def holds_cube(self) -> bool | None:
        p = self.gripper_pulse()
        self.log(f'[arm] gripper pulse {p}')
        return None if p is None else p < int(self.cfg['arm']['gripper_empty_pulse'])

    def fresh_frame(self, timeout: float = 3.0):
        self.arm.image = None
        t0 = time.time()
        while self.arm.image is None and time.time() - t0 < timeout:
            self.rclpy.spin_once(self.arm, timeout_sec=0.05)
        return None if self.arm.image is None else self.arm.image.copy()

    @staticmethod
    def jpeg(bgr) -> bytes:
        import cv2
        ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes() if ok else b''

    def image_bytes(self) -> bytes:
        bgr = self.fresh_frame()
        if bgr is None:
            self.log('[cam] no image')
            return b''
        return self.jpeg(bgr)

    def detector(self):
        """YOLO cube detector, loaded on first use (takes a few seconds)."""
        if self._detector is None:
            from .detector import CubeDetector
            self._detector = CubeDetector(self)
        return self._detector

    def labeler(self):
        """SIFT matcher over reference_images/, loaded on first use."""
        if self._labeler is None:
            from .sift_label import SiftLabeler
            self._labeler = SiftLabeler(log=self.log)
        return self._labeler

    def tcp(self):
        """Current TCP 4x4 pose in the arm base frame."""
        import numpy as np
        return np.array(self.fk(self.arm.get_joint_positions(), target='tcp'))

    # ------------------------------------------------------------ Gemini
    @staticmethod
    def image_part(data: bytes):
        from google.genai import types
        return types.Part.from_bytes(data=data, mime_type='image/jpeg')

    def gemini_json(self, contents, schema: dict):
        from google import genai
        from google.genai import types
        if self._gemini is None:
            # 30 s per request: without it a dead network hangs here forever, with no retry
            self._gemini = genai.Client(api_key=os.environ['API_KEY'],
                                        http_options=types.HttpOptions(timeout=30_000))
        cfg = types.GenerateContentConfig(response_mime_type='application/json',
                                          response_schema=schema, temperature=0.0)
        for attempt in range(3):
            try:
                self.log(f'[gemini] asking {self.cfg["gemini_model"]} (try {attempt + 1})')
                r = self._gemini.models.generate_content(
                    model=self.cfg['gemini_model'], contents=contents, config=cfg)
                return json.loads(r.text)
            except Exception as e:
                self.log(f'[gemini] try {attempt + 1}: {e}')
                time.sleep(3.0)
        raise RuntimeError('Gemini failed 3 times')

    def ask_plan(self, instruction: str) -> list | None:
        plan, err = None, ''
        for attempt in range(PLAN_TRIES):
            prompt = build_prompt(self.world, self.cfg, instruction, err, plan)
            plan = self.gemini_json([prompt], PLAN_SCHEMA)
            self.log('[plan] ' + ' | '.join(f'{s["action"]} {s.get("arg", "")}'.strip() for s in plan))
            ok, err = check_plan(plan, self.world, self.cfg, self.current_zone, self.holding)
            if ok:
                return plan
            self.log(f'[plan] rejected: {err}')
        return None

    # ------------------------------------------------------------ navigation
    def _pose(self, name: str):
        from geometry_msgs.msg import PoseStamped
        x, y, yaw = self.cfg['waypoints'][name]
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = self.nav.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def nav_to(self, name: str) -> tuple[bool, str]:
        from nav2_simple_commander.robot_navigator import TaskResult
        if self.nav is None:
            return False, 'started without Nav2'
        if not self.base.near_home():             # at a zone: Nav2 refuses to plan from the inflation
            ok, why = self.base.back_up()
            if not ok:
                self.log(f'[base] back_up: {why}')
        why = ''
        for attempt in range(2):
            self.nav.goToPose(self._pose(name))
            t0 = time.time()
            while not self.nav.isTaskComplete():
                if time.time() - t0 > 60.0:
                    self.nav.cancelTask()
                    why = 'timeout'
                    break
                time.sleep(0.05)
            if self.nav.getResult() == TaskResult.SUCCEEDED:
                return True, ''
            why = why or str(self.nav.getResult())
            self.nav.clearAllCostmaps()
            time.sleep(0.5)
        return False, f'Nav2 to {name}: {why}'

    # ------------------------------------------------------------ the seven actions
    def goto(self, zone: str, short: bool = False) -> tuple[bool, str]:
        """short=True (scan only): Nav2, square up, LiDAR to stop_dist; no center_sides / final_move."""
        name = self.world.resolve(zone)
        if name is None:
            return False, f'unknown zone {zone!r} (zones: {list(self.world.zones)})'
        if name == self.current_zone:
            if self.short_goto and not short:       # left there by the scan: do the rest of the approach
                self.short_goto = False
                return self.base.finish_approach()
            return True, 'already there'
        self.carry()
        self.short_goto = False
        ok, why = self.nav_to(name)
        if not ok:
            return False, why
        self.current_zone = None
        ok, why = self.base.approach_wall(short=short)
        self.current_zone = name
        self.short_goto = short
        return ok, why

    def pick(self, color: str, ag: str = 'pick_cube') -> tuple[bool, str]:
        """ag: pick_cube, or pick_cube_close1 on the retry after a failed pick."""
        color = (color or '').strip().lower()
        if color not in COLORS:
            return False, f'color must be one of {COLORS}'
        if self.holding:
            return False, f'already holding {self.holding}'
        self.gripper_open()
        if not self.run_ag(ag):
            return False, f'action group {ag} missing'
        self.gripper_close()
        held = self.holds_cube()
        self.carry()
        if held is False:
            self.gripper_open()
            return False, 'gripper closed on nothing'
        self.holding = color
        if self.current_zone in self.world.zones:
            self.world.zones[self.current_zone].cubes[color] = False
        return True, ''

    def place(self) -> tuple[bool, str]:
        if not self.run_ag('place_zone'):
            return False, 'action group place_zone missing'
        self.gripper_open()
        return self._put_down()

    def stack(self) -> tuple[bool, str]:
        if not self.run_ag('stack'):
            return False, 'action group stack missing'
        if not self.run_ag('pick_cube'):
            return False, 'action group pick_cube missing'
        return self._put_down()

    def _put_down(self) -> tuple[bool, str]:
        self.carry()
        if self.current_zone in self.world.zones and self.holding:
            self.world.zones[self.current_zone].cubes[self.holding] = True
        self.holding = None
        return True, ''

    def insert_in_hole(self) -> tuple[bool, str]:
        if not self.run_ag('insert_hole'):
            return False, 'action group insert_hole missing'
        self.gripper_open()
        self.carry()
        self.holding = None
        return True, ''

    def push_button(self) -> tuple[bool, str]:
        self.gripper_close()
        if not self.run_ag('push_button'):
            return False, 'action group push_button missing'
        self.carry()
        return True, ''

    def return_home(self) -> tuple[bool, str]:
        self.carry()
        ok, why = self.nav_to('home')
        self.current_zone = None
        return ok, why

    # ------------------------------------------------------------ run a plan
    def execute(self, plan: list) -> bool:
        if not plan or plan[-1].get('action') != 'return_home':
            plan = list(plan or []) + [{'action': 'return_home', 'arg': ''}]
        interrupted = False
        try:
            for step in plan[:-1]:
                ok, _ = self.run(step['action'], step.get('arg', ''))
                if not ok:
                    retry = 'pick_close1' if step['action'] == 'pick' else step['action']
                    self.log(f'[run] retrying once ({retry})')
                    ok, _ = self.run(retry, step.get('arg', ''))
                if not ok and step['action'] == 'pick':   # never abort on a pick: assume it is held
                    color = step.get('arg', '').strip().lower()
                    self.log(f'[run] pick failed twice, continuing as if holding {color}')
                    self.gripper_close()             # keep it closed, as if a cube is in it
                    self.holding = color
                    if self.current_zone in self.world.zones:
                        self.world.zones[self.current_zone].cubes[color] = False
                elif not ok:
                    self.log('[run] step failed twice, going home')
                    return False
            return True
        except KeyboardInterrupt:           # Ctrl+C: no place, no return home; the caller halts
            interrupted = True
            raise
        finally:
            if not interrupted:
                if self.holding:
                    self.log(f'[run] still holding {self.holding}, placing it here before going home')
                    self.run('place')
                self.run('return_home')

    def halt(self):
        """Ctrl+C: stop the base and cancel any Nav2 goal, right where the robot is."""
        try:
            self.base.stop()
        except Exception as e:
            self.log(f'[halt] base stop: {e}')
        try:
            if self.nav is not None and getattr(self.nav, 'result_future', None) is not None:
                self.nav.cancelTask()
        except Exception as e:
            self.log(f'[halt] Nav2 cancel: {e}')

    def shutdown(self):
        try:
            self.base.stop()
            if self.nav is not None:
                self.nav.destroy_node()
            self.arm.destroy_node()
        finally:
            if self.rclpy.ok():
                self.rclpy.shutdown()


class VoiceLink:
    """Instruction from stt/stt_gui.py (through rosbridge) and status messages back to it."""

    def __init__(self, node, rclpy):
        from std_msgs.msg import String
        self.String, self.node, self.rclpy = String, node, rclpy
        self.pub = node.create_publisher(String, STATUS_TOPIC, 10)

    def say(self, text: str):
        self.pub.publish(self.String(data=text))

    def wait_instruction(self, log=print) -> str:
        got = []
        sub = self.node.create_subscription(self.String, VOICE_TOPIC, lambda msg: got.append(msg.data), 10)
        log(f'[voice] waiting for an instruction on {VOICE_TOPIC}')
        last = 0.0
        try:
            while True:
                while got:
                    text = got.pop(0).strip()
                    if text.startswith(VOICE_PREFIX):
                        text = text[len(VOICE_PREFIX):].strip()
                    if text:
                        return text
                if time.time() - last > 2.0:     # repeat: the GUI may connect after we start
                    self.say('🟢 Robot is ready! Waiting for voice command...')
                    last = time.time()
                self.rclpy.spin_once(self.node, timeout_sec=0.1)
        finally:
            self.node.destroy_subscription(sub)


# =============================================================== main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('instruction', nargs='*')
    ap.add_argument('--noscan', action='store_true',
                    help='use the saved world.json instead of scanning (scans anyway if there is none)')
    ap.add_argument('--plan-only', action='store_true', help='print the plan, do not run it')
    ap.add_argument('--voice', action='store_true',
                    help=f'wait for the instruction from the STT GUI on {VOICE_TOPIC}')
    args = ap.parse_args()
    instruction = ' '.join(args.instruction).strip()
    if not instruction and not args.voice:
        instruction = input('Instruction: ').strip()

    m = Mission()
    voice = VoiceLink(m.arm, m.rclpy) if args.voice else None
    say = voice.say if voice else (lambda text: None)
    left_home = False       # the robot drove away (scan) and must come back
    executed = False        # execute() goes home by itself
    interrupted = False     # Ctrl+C: stop where we are and quit, no return home
    try:
        if not args.noscan or World.load() is None:
            if args.noscan:
                m.log('[scan] --noscan given but there is no world.json; scanning')
            from .scan import scan_all
            say('🔎 Scanning zones...')
            left_home = True
            scan_all(m)
        m.log('[world]\n' + m.world.summary())

        if voice:
            instruction = voice.wait_instruction(m.log)
            m.log(f'[voice] {instruction}')
        say(f'🧠 Planning: {instruction[:40]}')
        try:
            plan = m.ask_plan(instruction)
        except Exception as e:             # Gemini unreachable after its own retries
            m.log(f'[plan] Gemini error: {type(e).__name__}: {e}')
            plan = None
        if plan is None:
            m.log(f'[plan] no valid plan after {PLAN_TRIES} tries; stopping')
            say('❌ No valid plan; going home')
            return
        if args.plan_only:
            print(json.dumps(plan, indent=1))
            say('📝 Plan printed (--plan-only)')
            return

        say('🤖 Executing plan...')
        executed = True
        ok = m.execute(plan)
        say('✅ Mission done, back home' if ok else '⚠️ A step failed; went home')
    except KeyboardInterrupt:
        interrupted = True
        m.halt()
        m.log('[run] Ctrl+C: stopped where the robot is')
    finally:
        try:
            if left_home and not executed and not interrupted:
                m.log('[run] no plan was run; returning home')
                m.return_home()
        except KeyboardInterrupt:          # Ctrl+C while going home: stop there
            m.halt()
        finally:
            m.shutdown()


if __name__ == '__main__':
    main()
