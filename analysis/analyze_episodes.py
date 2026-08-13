#!/usr/bin/env python3
"""Extract paired strategic features from Kaggriculture replay JSON files.

The extractor deliberately separates requested actions from state-derived values.
Top agents are tape-like and usually issue valid orders, but requested sell volume
is still only a proxy for executed volume.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


PRODUCTS = (
    "WHEAT",
    "CARROT",
    "TOMATO",
    "STRAWBERRY",
    "MELON",
    "EGG",
    "MILK",
    "WOOL",
    "FERTILIZER",
)
PREMIUM = {"STRAWBERRY", "MELON", "MILK", "WOOL"}


def safe_obs(agent_state: dict) -> dict:
    return agent_state.get("observation") or {}


def summarize_player(replay: dict, player: int) -> dict:
    name = replay.get("info", {}).get("TeamNames", [f"player_{player}"] * 2)[player]
    features: dict[str, object] = {
        "episode_id": replay.get("info", {}).get("EpisodeId"),
        "seed": replay.get("info", {}).get("seed"),
        "player": player,
        "name": name,
    }
    op_counts: Counter[str] = Counter()
    market_counts: Counter[str] = Counter()
    sells: Counter[str] = Counter()
    requested_sells: Counter[str] = Counter()
    sell_orders: Counter[str] = Counter()
    floor_sells: Counter[str] = Counter()
    order_start_value: Counter[str] = Counter()
    buys: Counter[str] = Counter()
    plants: Counter[str] = Counter()
    sell_steps: dict[str, list[int]] = defaultdict(list)
    actual_sell_by_step: dict[int, Counter[str]] = defaultdict(Counter)
    sales_events: list[dict] = []
    money_by_day: dict[int, float] = {}

    steps = replay["steps"]
    for step_idx, pair in enumerate(steps):
        state = pair[player]
        obs = safe_obs(state)
        day = int(obs.get("day", step_idx // 24))
        if obs.get("farms"):
            money_by_day.setdefault(day, float(obs["farms"][player]["money"]))

        action = state.get("action") or {}
        unit_actions = [action.get("farmer") or ["PASS"]] + (action.get("hands") or [])
        for unit_action in unit_actions:
            if not unit_action:
                continue
            op = str(unit_action[0])
            op_counts[op] += 1
            if op == "PLANT" and len(unit_action) > 1:
                plants[str(unit_action[1])] += 1

        # The action stored at index s was selected from the observation at s-1.
        pre_obs = safe_obs(steps[step_idx - 1][player]) if step_idx else obs
        prices = pre_obs.get("market", {}).get("prices", {})
        holdings: Counter[str] = Counter(pre_obs.get("private", {}).get("shed", {}))
        for inventory in pre_obs.get("private", {}).get("inventories", []):
            holdings.update(inventory)
        for order in action.get("market") or []:
            if not order:
                continue
            op = str(order[0])
            market_counts[op] += 1
            if op == "SELL" and len(order) >= 3:
                item, qty = str(order[1]), int(order[2])
                requested_sells[item] += qty
                actual_qty = min(qty, max(0, holdings[item]))
                holdings[item] -= actual_qty
                sells[item] += actual_qty
                actual_sell_by_step[max(0, step_idx - 1)][item] += actual_qty
                order_start_value[item] += actual_qty * int(prices.get(item, 0))
                if actual_qty:
                    sales_events.append(
                        {
                            "episode_id": replay.get("info", {}).get("EpisodeId"),
                            "player": player,
                            "name": name,
                            "step": max(0, step_idx - 1),
                            "day": int(pre_obs.get("day", max(0, step_idx - 1) // 24)),
                            "hour": int(pre_obs.get("hour", max(0, step_idx - 1) % 24)),
                            "product": item,
                            "quantity": actual_qty,
                            "requested_quantity": qty,
                            "order_start_price": int(prices.get(item, 0)),
                        }
                    )
                    sell_orders[item] += 1
                    sell_steps[item].append(max(0, step_idx - 1))
                    if int(prices.get(item, 0)) <= 1:
                        floor_sells[item] += actual_qty
            elif op.startswith("BUY_") and len(order) >= 3:
                buys[f"{op}:{order[1]}"] += int(order[2])
                if op == "BUY_PRODUCT":
                    # This is an upper bound when the player cannot afford the full order.
                    holdings[str(order[1])] += int(order[2])
            elif op in {"HIRE", "BUY_LAND"}:
                buys[op] += 1

    final_state = steps[-1][player]
    final_obs = safe_obs(final_state)
    farm = final_obs.get("farms", [{}] * (player + 1))[player]
    private = final_obs.get("private", {})
    tile_counts: Counter[str] = Counter()
    held_yield: Counter[str] = Counter()
    for row in farm.get("tiles", []):
        for tile in row:
            if not isinstance(tile, dict):
                continue
            kind = tile.get("kind", "UNKNOWN")
            if kind == "PLANT":
                label = str(tile.get("crop", "UNKNOWN"))
            elif kind in {"COOP", "PASTURE"}:
                label = str(tile.get("animal") or f"EMPTY_{kind}")
            else:
                label = str(kind)
            tile_counts[label] += 1
            if tile.get("yield_units"):
                held_yield[label] += int(tile["yield_units"])

    reward = float(final_state.get("reward") or farm.get("money") or 0)
    features.update(
        {
            "reward": reward,
            "final_money": float(farm.get("money", reward)),
            "lands": len(farm.get("unlocked_quadrants", [])),
            "hires": int(buys.get("HIRE", 0)),
            "buy_land_orders": int(buys.get("BUY_LAND", 0)),
            "care_actions": int(op_counts.get("CARE", 0)),
            "feed_actions": int(op_counts.get("FEED", 0)),
            "water_actions": int(op_counts.get("WATER", 0)),
            "harvest_actions": int(op_counts.get("HARVEST", 0)),
            "fertilize_actions": int(op_counts.get("FERTILIZE", 0)),
            "collect_fertilizer_actions": int(op_counts.get("COLLECT_FERTILIZER", 0)),
            "dig_actions": int(op_counts.get("DIG", 0)),
            "pass_actions": int(op_counts.get("PASS", 0)),
            "total_sell": sum(sells.values()),
            "premium_sell": sum(sells[p] for p in PREMIUM),
            "total_requested_sell": sum(requested_sells.values()),
            "premium_requested_sell": sum(requested_sells[p] for p in PREMIUM),
            "floor_sell": sum(floor_sells.values()),
            "money_day_10": money_by_day.get(10),
            "money_day_20": money_by_day.get(20),
            "money_day_29": money_by_day.get(29),
        }
    )
    for product in PRODUCTS:
        qty = sells[product]
        features[f"sell_{product}"] = qty
        features[f"requested_sell_{product}"] = requested_sells[product]
        features[f"sell_orders_{product}"] = sell_orders[product]
        features[f"floor_sell_{product}"] = floor_sells[product]
        features[f"order_start_value_{product}"] = order_start_value[product]
        features[f"avg_order_start_price_{product}"] = (
            order_start_value[product] / qty if qty else None
        )
        features[f"plant_{product}"] = plants[product]
        features[f"final_shed_{product}"] = int(private.get("shed", {}).get(product, 0))
        features[f"final_tiles_{product}"] = tile_counts[product]
        features[f"final_held_yield_{product}"] = held_yield[product]
        seq = sell_steps.get(product, [])
        features[f"first_sell_step_{product}"] = min(seq) if seq else None
        features[f"last_sell_step_{product}"] = max(seq) if seq else None
    for key, value in buys.items():
        features[f"buy_{key}"] = value
    features["_sells"] = dict(sells)
    features["_sell_steps"] = {k: v for k, v in sell_steps.items()}
    features["_actual_sell_by_step"] = {k: dict(v) for k, v in actual_sell_by_step.items()}
    features["_sales_events"] = sales_events
    features["_ops"] = dict(op_counts)
    features["_tiles"] = dict(tile_counts)
    features["_shops"] = Counter(final_obs.get("town", {}).get("unlocked_shops", []))
    return features


def paired_features(replay: dict, players: list[dict]) -> dict:
    p0, p1 = players
    same_step = Counter()
    all_steps = set(p0["_actual_sell_by_step"]) | set(p1["_actual_sell_by_step"])
    for step_idx in all_steps:
        per_player = [
            Counter(p0["_actual_sell_by_step"].get(step_idx, {})),
            Counter(p1["_actual_sell_by_step"].get(step_idx, {})),
        ]
        for product in PRODUCTS:
            same_step[product] += min(per_player[0][product], per_player[1][product])

    overlap = {p: min(int(p0[f"sell_{p}"]), int(p1[f"sell_{p}"])) for p in PRODUCTS}
    rewards = [float(p0["reward"]), float(p1["reward"])]
    winner = None if rewards[0] == rewards[1] else int(rewards[1] > rewards[0])
    result = {
        "episode_id": p0["episode_id"],
        "player_0": p0["name"],
        "player_1": p1["name"],
        "reward_0": rewards[0],
        "reward_1": rewards[1],
        "winner": winner,
        "margin_abs": abs(rewards[0] - rewards[1]),
        "sell_overlap_total": sum(overlap.values()),
        "sell_overlap_premium": sum(overlap[p] for p in PREMIUM),
        "same_step_sell_total": sum(same_step.values()),
        "same_step_sell_premium": sum(same_step[p] for p in PREMIUM),
        **{f"overlap_{p}": overlap[p] for p in PRODUCTS},
        **{f"same_step_{p}": same_step[p] for p in PRODUCTS},
        "shops": dict(p0["_shops"]),
    }
    observations = [safe_obs(pair[0]) for pair in replay["steps"]]
    for product in PRODUCTS:
        prices = [int(obs["market"]["prices"][product]) for obs in observations if obs.get("market")]
        inventories = [int(obs["market"]["inventory"][product]) for obs in observations if obs.get("market")]
        result[f"combined_sell_{product}"] = int(p0[f"sell_{product}"]) + int(p1[f"sell_{product}"])
        result[f"min_price_{product}"] = min(prices)
        result[f"max_price_{product}"] = max(prices)
        result[f"mean_price_{product}"] = statistics.mean(prices)
        result[f"floor_steps_{product}"] = sum(price <= 1 for price in prices)
        result[f"final_price_{product}"] = prices[-1]
        result[f"final_inventory_{product}"] = inventories[-1]
        result[f"max_inventory_{product}"] = max(inventories)
    return result


def scalar_view(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def paired_win_differences(players_by_episode: dict[int, list[dict]]) -> list[tuple[str, float, float, int]]:
    metrics = [
        "hires",
        "lands",
        "care_actions",
        "feed_actions",
        "water_actions",
        "harvest_actions",
        "fertilize_actions",
        "collect_fertilizer_actions",
        "dig_actions",
        "total_sell",
        "premium_sell",
        "total_requested_sell",
        "premium_requested_sell",
        "floor_sell",
    ] + [f"sell_{p}" for p in PRODUCTS] + [f"plant_{p}" for p in PRODUCTS]
    result = []
    for metric in metrics:
        diffs = []
        for pair in players_by_episode.values():
            if len(pair) != 2 or pair[0]["reward"] == pair[1]["reward"]:
                continue
            win, lose = sorted(pair, key=lambda x: x["reward"], reverse=True)
            diffs.append(float(win.get(metric, 0) or 0) - float(lose.get(metric, 0) or 0))
        if diffs:
            result.append((metric, statistics.mean(diffs), statistics.median(diffs), sum(d > 0 for d in diffs)))
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("replay_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("analysis/output"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    player_rows: list[dict] = []
    episode_rows: list[dict] = []
    players_by_episode: dict[int, list[dict]] = {}
    files = sorted(args.replay_dir.glob("*.json"))
    for index, path in enumerate(files, 1):
        with path.open(encoding="utf-8") as handle:
            replay = json.load(handle)
        players = [summarize_player(replay, p) for p in (0, 1)]
        players_by_episode[int(players[0]["episode_id"])] = players
        player_rows.extend(players)
        episode_rows.append(paired_features(replay, players))
        print(f"[{index}/{len(files)}] {path.name}")

    write_csv(args.out / "player_features.csv", [scalar_view(r) for r in player_rows])
    write_csv(args.out / "sales.csv", [event for row in player_rows for event in row["_sales_events"]])
    serial_episode_rows = [{**r, "shops": json.dumps(r["shops"], sort_keys=True)} for r in episode_rows]
    write_csv(args.out / "episode_features.csv", serial_episode_rows)

    agent_stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in player_rows:
        stats = agent_stats[str(row["name"])]
        stats["games"] += 1
        stats["reward_sum"] += float(row["reward"])
    for episode_id, pair in players_by_episode.items():
        if pair[0]["reward"] == pair[1]["reward"]:
            continue
        winner = max(pair, key=lambda x: x["reward"])
        agent_stats[str(winner["name"])]["wins"] += 1

    summary = {
        "episode_count": len(episode_rows),
        "player_count": len(player_rows),
        "reward": {
            "mean": statistics.mean(float(r["reward"]) for r in player_rows),
            "median": statistics.median(float(r["reward"]) for r in player_rows),
            "min": min(float(r["reward"]) for r in player_rows),
            "max": max(float(r["reward"]) for r in player_rows),
        },
        "collision": {
            "mean_sell_overlap_total": statistics.mean(float(r["sell_overlap_total"]) for r in episode_rows),
            "mean_sell_overlap_premium": statistics.mean(float(r["sell_overlap_premium"]) for r in episode_rows),
            "mean_same_step_sell_total": statistics.mean(float(r["same_step_sell_total"]) for r in episode_rows),
            "mean_same_step_sell_premium": statistics.mean(float(r["same_step_sell_premium"]) for r in episode_rows),
        },
        "agent_stats": {
            name: {
                "games": int(stats["games"]),
                "wins": int(stats["wins"]),
                "win_rate": stats["wins"] / stats["games"],
                "mean_reward": stats["reward_sum"] / stats["games"],
            }
            for name, stats in sorted(agent_stats.items(), key=lambda kv: -kv[1]["games"])
        },
        "winner_minus_loser": [
            {"metric": metric, "mean": mean, "median": median, "positive_games": positive}
            for metric, mean, median, positive in paired_win_differences(players_by_episode)
        ],
    }
    with (args.out / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
