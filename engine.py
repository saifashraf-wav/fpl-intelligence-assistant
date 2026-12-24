"""Read-only FPL decision support using an existing prediction snapshot."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
import math
import re

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

SQUAD_COUNTS = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
START_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
START_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
POSITIONS = list(SQUAD_COUNTS)
REQUIRED = {"player_id", "player_name", "team_name", "position", "price",
            "status", "predicted_points", "fixture_count", "gameweek"}


def load_snapshot(source) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(source)
    missing = REQUIRED.difference(df.columns)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    df = df.copy()
    for col in ["player_id", "price", "fixture_count", "gameweek"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or not np.isfinite(df[col]).all():
            raise ValueError(f"Invalid or missing values in {col}.")
    for col in ["player_id", "fixture_count", "gameweek"]:
        if (df[col] % 1 != 0).any():
            raise ValueError(f"{col} must contain integers.")
        df[col] = df[col].astype(int)
    if df.empty or df["player_id"].duplicated().any() or (df["player_id"] <= 0).any():
        raise ValueError("The snapshot must contain one row per player ID.")
    if df["gameweek"].nunique() != 1 or not 1 <= df["gameweek"].iloc[0] <= 38:
        raise ValueError("The CSV must contain predictions for exactly one gameweek.")
    if (df["price"] <= 0).any() or (df["fixture_count"] < 0).any():
        raise ValueError("Invalid prices or fixture counts.")
    if not np.allclose(df["price"] * 10, np.round(df["price"] * 10)):
        raise ValueError("FPL player prices must be in £0.1m increments.")
    if df[["player_name", "team_name", "position", "status"]].isna().any().any():
        raise ValueError("A player name, club, position or status is missing.")
    df["position"] = df["position"].str.upper().replace({"GKP": "GK"})
    if not df["position"].isin(POSITIONS).all():
        raise ValueError("Unknown position in snapshot.")
    df["predicted_points"] = pd.to_numeric(df["predicted_points"], errors="coerce")
    df.loc[~np.isfinite(df["predicted_points"]), "predicted_points"] = np.nan
    df["price_units"] = (df["price"] * 10).round().astype(int)
    df["value"] = df["predicted_points"] / df["price"]
    return df.reset_index(drop=True), int(df["gameweek"].iloc[0])


def eligible(df: pd.DataFrame, *, require_fixture: bool = False) -> pd.DataFrame:
    mask = df["status"].eq("a") & df["predicted_points"].notna()
    if require_fixture:
        mask &= df["fixture_count"].gt(0)
    return df.loc[mask].copy()


def parse_entry_id(value: str) -> int:
    value = value.strip()
    if value.isdigit():
        result = int(value)
    else:
        match = re.search(r"/entry/(\d+)(?:/|$|\?)", value)
        if not match:
            raise ValueError("Enter a numeric FPL team ID or a link containing /entry/ID/.")
        result = int(match.group(1))
    if result <= 0:
        raise ValueError("The team ID must be positive.")
    return result


def validate_squad(squad: pd.DataFrame) -> list[str]:
    errors = []
    if len(squad) != 15 or squad["player_id"].nunique() != 15:
        errors.append("Select 15 distinct players.")
    actual = squad["position"].value_counts().to_dict()
    for position, required in SQUAD_COUNTS.items():
        if actual.get(position, 0) != required:
            errors.append(f"Need {required} {position}; selected {actual.get(position, 0)}.")
    if (squad["team_name"].value_counts() > 3).any():
        # A real existing squad can temporarily exceed the cap after a real-life transfer.
        errors.append("A club has more than three players; edit the squad before planning transfers.")
    return errors


@dataclass
class Lineup:
    starters: list[int]
    captain: int
    vice: int
    xi_points: float
    total: float


def best_lineup(squad: pd.DataFrame) -> Lineup | None:
    """Enumerate legal formations, maximizing starting points plus captain points."""
    pool = eligible(squad)
    by_position = {
        pos: list(pool[pool["position"].eq(pos)]
                  .sort_values(["predicted_points", "player_id"], ascending=[False, True])
                  [["player_id", "predicted_points"]].itertuples(index=False, name=None))
        for pos in POSITIONS
    }
    best = None
    for defenders, midfielders, forwards in product(range(3, 6), range(2, 6), range(1, 4)):
        counts = {"GK": 1, "DEF": defenders, "MID": midfielders, "FWD": forwards}
        if sum(counts.values()) != 11:
            continue
        if any(len(by_position[pos]) < counts[pos] for pos in POSITIONS):
            continue
        xi = [item for pos in POSITIONS for item in by_position[pos][:counts[pos]]]
        ranked = sorted(xi, key=lambda x: (-float(x[1]), int(x[0])))
        points = sum(float(item[1]) for item in xi)
        total = points + float(ranked[0][1])
        candidate = Lineup([int(item[0]) for item in xi], int(ranked[0][0]),
                           int(ranked[1][0]), points, total)
        if best is None or candidate.total > best.total + 1e-9:
            best = candidate
    return best


def optimize_squad(df: pd.DataFrame, budget: float, time_limit: float = 20.0):
    """MILP: jointly choose a 15-player squad, legal XI and captain."""
    pool = eligible(df).reset_index(drop=True)
    n = len(pool)
    budget_units = round(float(budget) * 10)
    if n < 15:
        raise ValueError("Not enough players with usable predictions.")
    if any((pool["position"] == p).sum() < c for p, c in SQUAD_COUNTS.items()):
        raise ValueError("Not enough available predicted players in every position.")
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Budget must be positive.")
    # Three binary variable blocks: squad, starter, captain.
    rows, cols, values, lower, upper = [], [], [], [], []
    def add(items, lo, hi):
        r = len(lower)
        for j, val in items:
            rows.append(r); cols.append(int(j)); values.append(float(val))
        lower.append(lo); upper.append(hi)
    for pos, count in SQUAD_COUNTS.items():
        ids = np.flatnonzero(pool["position"].to_numpy() == pos)
        add([(i, 1) for i in ids], count, count)
        add([(n+i, 1) for i in ids], START_MIN[pos], START_MAX[pos])
    for _, group in pool.groupby("team_name"):
        add([(i, 1) for i in group.index], 0, 3)
    add(list(enumerate(pool["price_units"])), 0, budget_units)
    add([(n+i, 1) for i in range(n)], 11, 11)
    add([(2*n+i, 1) for i in range(n)], 1, 1)
    for i in range(n):
        add([(n+i, 1), (i, -1)], -np.inf, 0)
        add([(2*n+i, 1), (n+i, -1)], -np.inf, 0)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(lower), 3*n)).tocsc()
    p = pool["predicted_points"].to_numpy(float)
    # Tiny bench tie-break; total contribution is < .001 point.
    tie = .0005 / max(1., 15 * np.max(np.abs(p)))
    objective = -np.concatenate([tie * p, p, p])
    res = milp(objective, integrality=np.ones(3*n),
               bounds=Bounds(np.zeros(3*n), np.ones(3*n)),
               constraints=LinearConstraint(matrix, lower, upper),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if res.x is None:
        raise ValueError("No feasible squad found within the budget and time limit. Try a larger budget.")
    x = np.rint(res.x).astype(int)
    ax = matrix @ x
    if (np.abs(res.x-x) > 1e-4).any() or (ax < np.asarray(lower)-1e-5).any() or (ax > np.asarray(upper)+1e-5).any():
        raise ValueError("The solver did not return a valid integral squad. Try again.")
    squad = pool.loc[x[:n].astype(bool)].copy()
    lineup = best_lineup(squad)
    if validate_squad(squad) or lineup is None or squad["price_units"].sum() > budget_units:
        raise ValueError("Internal validation failed for the proposed squad.")
    return squad, lineup, res.status == 0


def transfer_options(df: pd.DataFrame, squad: pd.DataFrame, outgoing_id: int,
                     bank: float, selling_price: float) -> pd.DataFrame:
    """One same-position transfer with user-specified sale proceeds and bank."""
    if validate_squad(squad):
        raise ValueError("Select a valid 15-player squad first.")
    if (squad["player_id"] == outgoing_id).sum() != 1:
        raise ValueError("Select a player in your squad.")
    if not math.isfinite(bank) or not math.isfinite(selling_price) or bank < 0 or selling_price < 0:
        raise ValueError("Bank and selling price must be non-negative.")
    out = squad.loc[squad["player_id"] == outgoing_id].iloc[0]
    remaining = squad[squad["player_id"] != outgoing_id]
    budget = round(bank*10) + round(selling_price*10)
    current = best_lineup(squad)
    club_counts = Counter(remaining["team_name"])
    pool = eligible(df, require_fixture=True)
    pool = pool[
        (pool["position"] == out["position"]) &
        (pool["price_units"] <= budget) &
        (~pool["player_id"].isin(squad["player_id"]))
    ]
    results = []
    for _, incoming in pool.iterrows():
        if club_counts[incoming["team_name"]] >= 3:
            continue
        changed = pd.concat([remaining, incoming.to_frame().T], ignore_index=True)
        # Preserve numeric dtypes after concatenation with a mixed-type Series.
        changed["predicted_points"] = pd.to_numeric(changed["predicted_points"], errors="coerce")
        lineup = best_lineup(changed)
        if lineup is None:
            continue
        results.append({
            "player_id": int(incoming["player_id"]),
            "player_name": incoming["player_name"],
            "team_name": incoming["team_name"],
            "price": float(incoming["price"]),
            "predicted_points": float(incoming["predicted_points"]),
            "new_xi_with_captain": lineup.total,
            "gain": None if current is None else lineup.total-current.total,
            "bank_after": (budget-int(incoming["price_units"]))/10
        })
    if not results:
        return pd.DataFrame(columns=["player_id", "player_name", "team_name", "price",
                                     "predicted_points", "new_xi_with_captain", "gain", "bank_after"])
    return pd.DataFrame(results).sort_values(
        ["new_xi_with_captain", "predicted_points", "price"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
