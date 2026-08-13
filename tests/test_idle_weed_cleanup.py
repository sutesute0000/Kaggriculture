import copy
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("submission", ROOT / "main.py")
SUBMISSION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUBMISSION)


def observation(step, hour, farmer=(2, 0), hands=(), weeds=((0, 0),)):
    tiles = [[None for _ in range(10)] for _ in range(10)]
    for x, y in weeds:
        tiles[y][x] = {"kind": "WEED"}
    farms = [
        {
            "farmer": list(farmer),
            "hands": [list(position) for position in hands],
            "tiles": copy.deepcopy(tiles),
            "unlocked_quadrants": ["NW"],
        },
        {
            "farmer": [4, 4],
            "hands": [],
            "tiles": copy.deepcopy(tiles),
            "unlocked_quadrants": ["NW"],
        },
    ]
    return {
        "step": step,
        "player": 0,
        "day": step // 24,
        "hour": hour,
        "farms": farms,
        "private": {
            "shed": {},
            "inventories": [{} for _ in range(1 + len(hands))],
        },
    }


def pass_action(hand_count=0):
    return {
        "farmer": ["PASS"],
        "hands": [["PASS"] for _ in range(hand_count)],
        "market": [],
    }


class IdleWeedCleanupTest(unittest.TestCase):
    def setUp(self):
        SUBMISSION._WEED_BACKLOG[0] = {}
        SUBMISSION._WEED_ASSIGNMENTS[0] = {"day": -1, "targets": {}}
        SUBMISSION._LAST_STEP[0] = -1
        self.config = {"turnsPerDay": 24}

    def run_cleanup(self, obs, action):
        return SUBMISSION._idle_weed_cleanup(obs, action, obs["step"], self.config)

    def test_prefix_hash(self):
        canonical = json.dumps(
            SUBMISSION.PREFIX_ACTIONS,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        self.assertEqual(
            hashlib.sha256(canonical).hexdigest(),
            "dd584d77b9e69e7eb4f93b9e514d895740f72b9ed2f48145e1eb29dc18e1085c",
        )

    def test_reachable_weed_is_cleared_in_idle_suffix(self):
        result = self.run_cleanup(observation(20, 20), pass_action())
        self.assertEqual(result["farmer"], ["WEST"])
        result = self.run_cleanup(
            observation(21, 21, farmer=(1, 0)), pass_action()
        )
        self.assertEqual(result["farmer"], ["WEST"])
        result = self.run_cleanup(
            observation(22, 22, farmer=(0, 0)), pass_action()
        )
        self.assertEqual(result["farmer"], ["DIG"])

    def test_unreachable_weed_is_retried_next_day(self):
        result = self.run_cleanup(
            observation(23, 23, farmer=(2, 0)), pass_action()
        )
        self.assertEqual(result["farmer"], ["PASS"])
        self.assertEqual(SUBMISSION._WEED_BACKLOG[0][(0, 0)], 0)

        result = self.run_cleanup(
            observation(24, 0, farmer=(4, 4)), pass_action()
        )
        self.assertEqual(result["farmer"], ["WEST"])
        self.assertEqual(SUBMISSION._WEED_BACKLOG[0][(0, 0)], 0)

    def test_future_fixed_action_is_not_overwritten(self):
        result = self.run_cleanup(
            observation(0, 0, farmer=(1, 0)), pass_action()
        )
        self.assertEqual(result["farmer"], ["PASS"])

    def test_hand_wins_equal_distance_tie(self):
        result = self.run_cleanup(
            observation(10, 10, farmer=(1, 0), hands=((0, 1),)),
            pass_action(1),
        )
        self.assertEqual(result["farmer"], ["PASS"])
        self.assertEqual(result["hands"][0], ["NORTH"])

    def test_existing_dig_reserves_weed(self):
        result = self.run_cleanup(
            observation(10, 10, farmer=(0, 0), hands=((1, 0),)),
            {"farmer": ["DIG"], "hands": [["PASS"]], "market": []},
        )
        self.assertEqual(result["farmer"], ["DIG"])
        self.assertEqual(result["hands"][0], ["PASS"])


if __name__ == "__main__":
    unittest.main()
