"""Minimal Kaggriculture submission scaffold.

The first seven actions exactly reproduce researchstudio.site in episode
92644257.  Later strategy branches belong in ``branch_action``.  The only
runtime correction retained here is idle-unit weed cleanup.
"""

import copy


# Replay steps[1:8] for researchstudio.site (seat 1), episode 92644257.
# Canonical action SHA-256:
# dd584d77b9e69e7eb4f93b9e514d895740f72b9ed2f48145e1eb29dc18e1085c
PREFIX_ACTIONS = [
    {
        "farmer": ["BUILD_PASTURE"],
        "hands": [],
        "market": [
            ["HIRE"],
            ["HIRE"],
            ["HIRE"],
            ["HIRE"],
            ["HIRE"],
            ["BUY_ANIMAL", "COW", 2],
            ["BUY_ANIMAL", "SHEEP", 2],
            ["BUY_SEED", "MELON", 9],
            ["BUY_SEED", "WHEAT", 7],
        ],
    },
    {
        "farmer": ["WEST"],
        "hands": [
            ["WEST"],
            ["NORTH"],
            ["WEST"],
            ["WEST"],
            ["WEST"],
        ],
        "market": [],
    },
    {
        "farmer": ["WEST"],
        "hands": [
            ["WEST"],
            ["NORTH"],
            ["NORTH"],
            ["NORTH"],
            ["NORTH"],
        ],
        "market": [],
    },
    {
        "farmer": ["BUILD_PASTURE"],
        "hands": [
            ["BUILD_PASTURE"],
            ["BUILD_PASTURE"],
            ["PICKUP", "COW", 2],
            ["BUILD_PASTURE"],
            ["NORTH"],
        ],
        "market": [],
    },
    {
        "farmer": ["WEST"],
        "hands": [
            ["EAST"],
            ["WEST"],
            ["PLACE", "COW"],
            ["WEST"],
            ["BUILD_PASTURE"],
        ],
        "market": [],
    },
    {
        "farmer": ["PLANT", "MELON"],
        "hands": [
            ["PICKUP", "SHEEP", 2],
            ["NORTH"],
            ["NORTH"],
            ["PLANT", "MELON"],
            ["SOUTH"],
        ],
        "market": [["BUY_PRODUCT", "WHEAT", 1]],
    },
    {
        "farmer": ["WATER"],
        "hands": [
            ["PICKUP", "WHEAT", 1],
            ["PLANT", "MELON"],
            ["PLACE", "COW"],
            ["WATER"],
            ["SOUTH"],
        ],
        "market": [],
    },
]

TURNS_PER_DAY = 24

# State is separate for each seat because local evaluation may call both
# agents through the same imported module.
_WEED_BACKLOG = {0: {}, 1: {}}
_WEED_ASSIGNMENTS = {
    0: {"day": -1, "targets": {}},
    1: {"day": -1, "targets": {}},
}
_LAST_STEP = {0: -1, 1: -1}


def _seat(obs):
    return 1 if int(obs.get("player", 0) or 0) == 1 else 0


def _turns_per_day(config):
    try:
        value = (
            config.get("turnsPerDay", TURNS_PER_DAY)
            if hasattr(config, "get")
            else getattr(config, "turnsPerDay", TURNS_PER_DAY)
        )
        return max(1, int(value))
    except (AttributeError, TypeError, ValueError):
        return TURNS_PER_DAY


def _step(obs, turns_per_day):
    """Use framework step, with day/hour fallback for serialized seat-1 obs."""
    if obs.get("step") is not None:
        return max(0, int(obs["step"]))
    return max(
        0,
        int(obs.get("day", 0) or 0) * turns_per_day
        + int(obs.get("hour", 0) or 0),
    )


def _farm(obs, seat):
    farms = list(obs.get("farms", []) or [])
    return farms[seat] if seat < len(farms) else {}


def _pass_action(obs):
    farm = _farm(obs, _seat(obs))
    return {
        "farmer": ["PASS"],
        "hands": [["PASS"] for _ in (farm.get("hands", []) or [])],
        "market": [],
    }


def _align_hands(action, obs):
    expected = len(_farm(obs, _seat(obs)).get("hands", []) or [])
    hands = [list(item or ["PASS"]) for item in (action.get("hands") or [])]
    hands.extend([["PASS"] for _ in range(max(0, expected - len(hands)))])
    action["hands"] = hands[:expected]
    return action


def branch_action(obs, config=None):
    """Strategy extension point for turn 8 onward."""
    return _pass_action(obs)


def planned_action(obs, step, config=None):
    if step < len(PREFIX_ACTIONS):
        return copy.deepcopy(PREFIX_ACTIONS[step])
    return branch_action(obs, config)


def _planned_actor_action(step, actor):
    """Known fixed plan used only to identify an idle suffix on day 0."""
    if step >= len(PREFIX_ACTIONS):
        return ["PASS"]
    action = PREFIX_ACTIONS[step]
    if actor == "farmer":
        return list(action.get("farmer") or ["PASS"])
    hands = action.get("hands", []) or []
    return list(hands[actor] if actor < len(hands) else ["PASS"])


def _idle_route_suffix(step, day_end_step, actor):
    for future_step in range(step, day_end_step + 1):
        if _planned_actor_action(future_step, actor)[0] != "PASS":
            return False
    return True


def _step_toward(position, target):
    x, y = int(position[0]), int(position[1])
    tx, ty = int(target[0]), int(target[1])
    if x < tx:
        return ["EAST"]
    if x > tx:
        return ["WEST"]
    if y < ty:
        return ["SOUTH"]
    if y > ty:
        return ["NORTH"]
    return ["DIG"]


def _observed_weeds(farm):
    result = set()
    for y, row in enumerate(farm.get("tiles", []) or []):
        for x, tile in enumerate(row if isinstance(row, list) else []):
            if isinstance(tile, dict) and tile.get("kind") == "WEED":
                result.add((x, y))
    return result


def _idle_weed_cleanup(obs, action, step, config=None):
    """Clear weeds with units whose remaining fixed actions today are PASS.

    A unit is used only if travel distance plus one DIG fits before day-end.
    Otherwise the weed stays in the backlog and is retried the next day.
    """
    action = _align_hands(action, obs)
    seat = _seat(obs)
    turns_per_day = _turns_per_day(config)

    if step == 0 or step < _LAST_STEP[seat]:
        _WEED_BACKLOG[seat] = {}
        _WEED_ASSIGNMENTS[seat] = {"day": -1, "targets": {}}
    _LAST_STEP[seat] = step

    farm = _farm(obs, seat)
    weeds = _observed_weeds(farm)
    backlog = _WEED_BACKLOG[seat]
    for position in list(backlog):
        if position not in weeds:
            backlog.pop(position, None)

    day = int(obs.get("day", step // turns_per_day) or 0)
    for position in weeds:
        backlog.setdefault(position, day)
    if not backlog:
        _WEED_ASSIGNMENTS[seat] = {"day": day, "targets": {}}
        return action

    hour = int(obs.get("hour", step % turns_per_day) or 0)
    hour = min(max(0, hour), turns_per_day - 1)
    remaining_actions = turns_per_day - hour
    day_end_step = step + remaining_actions - 1

    positions = [farm.get("farmer"), *(farm.get("hands", []) or [])]
    unit_actions = [action.get("farmer", ["PASS"]), *(action.get("hands") or [])]

    # Do not send a second unit to a weed already being removed this turn.
    reserved_weeds = set()
    for position, unit_action in zip(positions, unit_actions):
        if (
            isinstance(position, (list, tuple))
            and len(position) >= 2
            and unit_action
            and unit_action[0] == "DIG"
        ):
            here = (int(position[0]), int(position[1]))
            if here in weeds:
                reserved_weeds.add(here)

    candidates = []
    for index, (position, unit_action) in enumerate(zip(positions, unit_actions)):
        actor = "farmer" if index == 0 else index - 1
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            continue
        if not unit_action or unit_action[0] != "PASS":
            continue
        if not _idle_route_suffix(step, day_end_step, actor):
            continue
        candidates.append((index, actor, (int(position[0]), int(position[1]))))

    assignment = _WEED_ASSIGNMENTS[seat]
    if assignment.get("day") != day:
        assignment = {"day": day, "targets": {}}
        _WEED_ASSIGNMENTS[seat] = assignment
    targets = assignment["targets"]
    by_actor = {actor: (index, position) for index, actor, position in candidates}
    used = set()

    # Keep existing assignments stable within a day.
    for actor, weed in list(targets.items()):
        if weed not in backlog or weed in reserved_weeds or actor not in by_actor:
            targets.pop(actor, None)
            continue
        index, position = by_actor[actor]
        distance = abs(position[0] - weed[0]) + abs(position[1] - weed[1])
        if distance + 1 > remaining_actions:
            targets.pop(actor, None)
            continue
        unit_actions[index] = _step_toward(position, weed)
        used.add(index)
        reserved_weeds.add(weed)

    # Old deferred weeds first, then top-to-bottom/left-to-right.
    for weed in sorted(backlog, key=lambda value: (backlog[value], value[1], value[0])):
        if weed in reserved_weeds:
            continue
        feasible = []
        for index, actor, position in candidates:
            if index in used:
                continue
            distance = abs(position[0] - weed[0]) + abs(position[1] - weed[1])
            if distance + 1 <= remaining_actions:
                feasible.append((distance, actor == "farmer", index, actor, position))
        if not feasible:
            continue
        _, _, index, actor, position = min(feasible)
        unit_actions[index] = _step_toward(position, weed)
        targets[actor] = weed
        used.add(index)
        reserved_weeds.add(weed)

    action["farmer"] = unit_actions[0]
    action["hands"] = unit_actions[1:]
    return _align_hands(action, obs)


def agent(obs, config=None):
    try:
        turns_per_day = _turns_per_day(config)
        step = _step(obs, turns_per_day)
        action = planned_action(obs, step, config)
        return _idle_weed_cleanup(obs, action, step, config)
    except Exception:
        return _pass_action(obs)
