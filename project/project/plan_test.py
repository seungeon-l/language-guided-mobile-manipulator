"""Try Gemini's planner on sample worlds, no robot needed.

    export API_KEY=...
    python3 -m project.plan_test                       # all cases below
    python3 -m project.plan_test "Swap the two cubes"  # your instruction on world 0
    python3 -m project.plan_test --world ~/.project_cache/world.json "..."

Same prompt, schema and plan check as llm.py (PLAN_TRIES = 3 tries, the error goes back to Gemini).
"""
import argparse
import json
import os
import sys
import time

from google import genai
from google.genai import types

from .llm import PLAN_SCHEMA, PLAN_TRIES, build_prompt, check_plan, load_config
from .world_state import World

WORLDS = [  # each zone starts with exactly one of: a cube, the hole, the button
    {'bottom_right': {'label': 'bird', 'cubes': {'blue': True}},
     'top_right': {'label': 'horse', 'cubes': {'red': True}},
     'bottom_left': {'label': 'cow', 'button': True}},
    {'bottom_right': {'label': 'horse', 'cubes': {'green': True}},
     'top_right': {'label': 'chair', 'hole': True},
     'bottom_left': {'label': 'dog', 'button': True}},
    {'bottom_right': {'label': 'horse', 'cubes': {'blue': True}},
     'top_right': {'label': 'cat', 'cubes': {'green': True}},
     'bottom_left': {'label': 'zebra', 'button': True}},
    {'bottom_right': {'label': 'bird', 'cubes': {'red': True}},
     'top_right': {'label': 'horse', 'cubes': {'blue': True}},
     'bottom_left': {'label': 'apple', 'hole': True}},
    {'bottom_right': {'label': 'bird', 'cubes': {'blue': True}},
     'top_right': {'label': 'horse', 'button': True},
     'bottom_left': {'label': 'apple', 'hole': True}},
]
CASES = [  # (world index, instruction)
    (0, 'Switch the cube in the bird zone and the cube in the horse zone.'),
    (1, 'Place the cube in the horse zone into the chair zone, then push the red button.'),
    (2, 'Stack the green cube onto the blue cube in the horse zone.'),
    (3, 'Place the cube in the bird zone into the horse zone, then insert the blue cube into the hole.'),
    (4, 'Place the cube in the bird zone into the horse zone, then insert the blue cube into the hole.'),
]


def plan(client, model, world, cfg, instruction):
    p, err = None, ''
    for attempt in range(PLAN_TRIES):
        for wait in (3, 3, 0):              # 503 "high demand" happens; retry like llm.py
            try:
                r = client.models.generate_content(
                    model=model, contents=[build_prompt(world, cfg, instruction, err, p)],
                    config=types.GenerateContentConfig(response_mime_type='application/json',
                                                       response_schema=PLAN_SCHEMA, temperature=0.0))
                break
            except Exception as e:
                if not wait:
                    raise
                print(f'    gemini: {str(e)[:60]}, retry in {wait} s')
                time.sleep(wait)
        p = json.loads(r.text)
        print(f'  try {attempt + 1}: ' + ' | '.join(f'{s["action"]} {s.get("arg", "")}'.strip() for s in p))
        ok, err = check_plan(p, world, cfg)
        if ok:
            return True
        print(f'    rejected: {err}')
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('instruction', nargs='*')
    ap.add_argument('--world', help='world.json to use instead of the samples')
    a = ap.parse_args()
    cfg = load_config(os.path.join(os.path.dirname(__file__), '..', 'config', 'mission.yaml'))
    client = genai.Client(api_key=os.environ['API_KEY'])
    worlds = [World.load(a.world)] if a.world else [World.from_dict(w) for w in WORLDS]
    cases = [(0, ' '.join(a.instruction))] if a.instruction else CASES
    shown, passed = None, 0
    for wi, text in cases:
        if wi != shown:
            print(f'\n=== world {wi}\n{worlds[wi].summary()}')
            shown = wi
        print(f'\n"{text}"')
        passed += plan(client, cfg['gemini_model'], worlds[wi], cfg, text)
    print(f'\n{passed}/{len(cases)} plans passed the check (still read them: the check only catches illegal plans)')
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == '__main__':
    main()
