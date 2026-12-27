"""World state: for each zone, its wall label, which cube colors are in it, and whether
the button / hole is there.

Pure Python (no ROS), so the plan check can be tested off the robot.
Saved to ~/.project_cache/world.json by scan.py.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

LABELS = ['airplane', 'apple', 'bicycle', 'bird', 'cat', 'cow', 'dog', 'horse', 'zebra']
COLORS = ['red', 'green', 'blue']
THINGS = ['button', 'hole']        # box-only YOLO classes
UNKNOWN = 'unknown'

DEFAULT_PATH = '~/.project_cache/world.json'


@dataclass
class Zone:
    name: str                                   # corner / waypoint name, e.g. bottom_left
    label: str = UNKNOWN                        # one of LABELS
    cubes: dict = field(default_factory=lambda: {c: False for c in COLORS})
    button: bool = False
    hole: bool = False

    def colors(self) -> list:
        return [c for c in COLORS if self.cubes.get(c)]


@dataclass
class World:
    zones: dict = field(default_factory=dict)   # name -> Zone

    @classmethod
    def empty(cls, names) -> 'World':
        return cls({n: Zone(n) for n in names})

    # ---------------------------------------------------------------- lookup
    def resolve(self, name_or_label: str) -> str | None:
        """Zone name from a zone name or a wall label ('horse' -> 'bottom_left')."""
        s = (name_or_label or '').strip().lower()
        if s in self.zones:
            return s
        for z in self.zones.values():
            if z.label == s:
                return z.name
        return None

    def zone_with(self, thing: str) -> str | None:
        """Zone that has the button / hole, if the scan saw one."""
        return next((z.name for z in self.zones.values() if getattr(z, thing)), None)

    def zone_of_cube(self, color: str) -> str | None:
        for z in self.zones.values():
            if z.cubes.get(color):
                return z.name
        return None

    def summary(self) -> str:
        """One line per zone, for the Gemini prompt and for printing."""
        lines = []
        for z in self.zones.values():
            cubes = ', '.join(z.colors()) or 'none'
            things = ''.join(f'; has the {t}' for t in THINGS if getattr(z, t))
            lines.append(f'- zone "{z.name}": image = {z.label}; cubes = {cubes}{things}')
        return '\n'.join(lines)

    # ---------------------------------------------------------------- disk
    def to_dict(self) -> dict:
        return {n: {'label': z.label, 'cubes': dict(z.cubes), 'button': z.button, 'hole': z.hole}
                for n, z in self.zones.items()}

    @classmethod
    def from_dict(cls, d: dict) -> 'World':
        w = cls()
        for n, v in d.items():
            cubes = {c: bool(v.get('cubes', {}).get(c, False)) for c in COLORS}
            w.zones[n] = Zone(n, v.get('label', UNKNOWN), cubes,
                              bool(v.get('button', False)), bool(v.get('hole', False)))
        return w

    def save(self, path: str = DEFAULT_PATH):
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str = DEFAULT_PATH) -> 'World | None':
        path = os.path.expanduser(path)
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            return cls.from_dict(json.load(f))
