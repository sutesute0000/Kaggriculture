"""Run main.py against the installed Kaggriculture engine.

This is an integration test, not submission code.  It checks the original
seven-turn replay, a complete season, and forced random-weed handling.
"""

import copy
import importlib.metadata
import importlib.util
import json
from pathlib import Path

from kaggle_environments import make


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPLAY = ROOT / "92644257.json"


def load_submission():
    spec = importlib.util.spec_from_file_location("submission", ROOT / "main.py")
    submission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(submission)
    return submission


def pass_action(obs):
    seat = int(obs.get("player", 0) or 0)
    hands = obs["farms"][seat].get("hands", [])
    return {
        "farmer": ["PASS"],
        "hands": [["PASS"] for _ in hands],
        "market": [],
    }


def tape_agent(actions, recorded):
    def agent(obs, _config):
        index = len(recorded)
        action = (
            copy.deepcopy(actions[index])
            if index < len(actions)
            else pass_action(obs)
        )
        recorded.append(copy.deepcopy(action))
        return action

    return agent


def record_agent(agent, recorded, observations=None):
    def wrapped(obs, config):
        action = agent(obs, config)
        recorded.append(copy.deepcopy(action))
        if observations is not None:
            observations.append(
                {
                    "step": int(obs.get("step", 0) or 0),
                    "day": int(obs.get("day", 0) or 0),
                    "hour": int(obs.get("hour", 0) or 0),
                    "farmer_position": copy.deepcopy(
                        obs["farms"][int(obs.get("player", 0) or 0)]["farmer"]
                    ),
                    "weeds": weed_positions(
                        obs["farms"][int(obs.get("player", 0) or 0)]
                    ),
                    "action": copy.deepcopy(action),
                }
            )
        return action

    return wrapped


def weed_positions(farm):
    result = []
    for y, row in enumerate(farm["tiles"]):
        for x, tile in enumerate(row):
            if isinstance(tile, dict) and tile.get("kind") == "WEED":
                result.append([x, y])
    return result


def nonempty_tiles(farm):
    result = []
    for y, row in enumerate(farm["tiles"]):
        for x, tile in enumerate(row):
            if tile is not None and tile != "LOCKED":
                result.append({"position": [x, y], "tile": tile})
    return result


def cut_summary(observation, seat):
    farm = observation["farms"][seat]
    return {
        "day": observation["day"],
        "hour": observation["hour"],
        "money": farm["money"],
        "farmer": farm["farmer"],
        "hands": farm["hands"],
        "seeds": {
            key: value
            for key, value in observation["private"]["seeds"].items()
            if value
        },
        "shed": {
            key: value
            for key, value in observation["private"]["shed"].items()
            if value
        },
        "inventories": observation["private"]["inventories"],
        "tiles": nonempty_tiles(farm),
    }


def run_original_prefix(source, submission):
    opponent_actions = [source["steps"][step][0]["action"] for step in range(1, 8)]
    opponent_recorded = []
    our_recorded = []
    env = make(
        "kaggriculture",
        configuration={"episodeSteps": 8, "seed": source["info"]["seed"]},
        debug=True,
    )
    env.run(
        [
            tape_agent(opponent_actions, opponent_recorded),
            record_agent(submission.agent, our_recorded),
        ]
    )

    got = env.steps[7][1].observation
    expected = source["steps"][7][1]["observation"]
    exact_state = (
        got["farms"] == expected["farms"]
        and got["private"] == expected["private"]
        and got["market"] == expected["market"]
    )
    assert our_recorded == submission.PREFIX_ACTIONS
    assert opponent_recorded == opponent_actions
    assert exact_state

    return {
        "seat": 1,
        "seed": source["info"]["seed"],
        "agent_calls": len(our_recorded),
        "prefix_exact": True,
        "state_exact": True,
        "cut": cut_summary(got, 1),
    }


def run_full_season(submission, seed):
    recorded = []
    env = make(
        "kaggriculture",
        configuration={"episodeSteps": 720, "seed": seed},
        debug=True,
    )
    env.run([record_agent(submission.agent, recorded), "pass"])

    assert recorded[:7] == submission.PREFIX_ACTIONS
    assert len(recorded) == 719
    assert len(env.steps) == 720
    assert all(state.status == "DONE" for state in env.steps[-1])

    return {
        "seat": 0,
        "seed": seed,
        "agent_calls": len(recorded),
        "replay_steps": len(env.steps),
        "prefix_exact": True,
        "statuses": [state.status for state in env.steps[-1]],
        "rewards": [state.reward for state in env.steps[-1]],
    }


def run_forced_weeds(submission, seed):
    recorded = []
    observations = []
    env = make(
        "kaggriculture",
        configuration={
            "episodeSteps": 50,
            "seed": seed,
            "weedSpawnChance": 1.0,
        },
        debug=True,
    )
    env.run(
        [record_agent(submission.agent, recorded, observations), "pass"]
    )

    assert recorded[:7] == submission.PREFIX_ACTIONS
    weed_frames = [frame for frame in observations if frame["weeds"]]
    dig_indices = [
        index
        for index, frame in enumerate(observations[:-1])
        if frame["action"]["farmer"][0] == "DIG"
        and frame["farmer_position"] in frame["weeds"]
    ]
    confirmed_removals = [
        observations[index]["farmer_position"]
        for index in dig_indices
        if observations[index]["farmer_position"]
        not in observations[index + 1]["weeds"]
    ]
    deferred = next(
        (
            frame
            for frame in observations
            if frame["day"] == 1
            and frame["hour"] == 23
            and frame["weeds"]
            and frame["action"]["farmer"] == ["PASS"]
        ),
        None,
    )
    resumed = next(
        (
            frame
            for frame in observations
            if frame["day"] == 2
            and frame["hour"] == 0
            and frame["action"]["farmer"] != ["PASS"]
        ),
        None,
    )

    assert weed_frames
    assert confirmed_removals
    assert deferred is not None
    assert resumed is not None

    first_weed = weed_frames[0]
    first_dig = observations[dig_indices[0]]
    return {
        "seat": 0,
        "seed": seed,
        "weed_spawn_chance": 1.0,
        "first_observed_weeds": {
            "step": first_weed["step"],
            "day": first_weed["day"],
            "hour": first_weed["hour"],
            "count": len(first_weed["weeds"]),
        },
        "first_confirmed_dig": {
            "step": first_dig["step"],
            "position": first_dig["farmer_position"],
        },
        "confirmed_removal_count": len(confirmed_removals),
        "insufficient_time_deferred": True,
        "cleanup_resumed_next_day": True,
        "statuses": [state.status for state in env.steps[-1]],
    }


def main():
    source = json.loads(SOURCE_REPLAY.read_text(encoding="utf-8"))
    seed = source["info"]["seed"]
    summary = {
        "engine": "kaggle-environments",
        "engine_version": importlib.metadata.version("kaggle-environments"),
        "original_prefix_replay": run_original_prefix(
            source, load_submission()
        ),
        "full_season_smoke": run_full_season(load_submission(), seed),
        "forced_weed_cleanup": run_forced_weeds(load_submission(), seed),
        "all_checks_passed": True,
    }
    output = ROOT / "tests" / "engine_smoke_result.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
