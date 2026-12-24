"""On-demand live forecast using the same features as the notebook."""
from __future__ import annotations

from urllib.request import Request, urlopen
import json
import time
import numpy as np
import pandas as pd

BASE_URL = "https://fantasy.premierleague.com/api/"


def fetch_json(endpoint: str):
    request = Request(BASE_URL+endpoint, headers={
        "User-Agent": "FPL-Intelligence-Educational/2.0",
        "Accept": "application/json"
    })
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def recent_features(completed_gws, model, fetch, pause=0.15):
    """Use at most eight completed rounds, retaining three observed rounds per player."""
    records = []
    for gw in completed_gws:
        event = fetch(f"event/{gw}/live/")
        for p in event["elements"]:
            n_fixtures = len({
                item["fixture"] for item in p.get("explain",[])
                if item.get("fixture") is not None
            })
            if not n_fixtures:
                continue
            row = {"player_id": int(p["id"]), "round": int(gw), "fixture_count": n_fixtures}
            for stat in model.stats:
                row[stat] = p["stats"].get(stat, np.nan)
            records.append(row)
        if pause:
            time.sleep(pause)
    cols = ["player_id"] + [f"avg_{s}_3" for s in model.stats]
    if not records:
        return pd.DataFrame({"player_id": pd.Series(dtype="int64"), **{name: pd.Series(dtype="float64") for name in cols[1:]}})
    history = pd.DataFrame(records)
    for stat in model.stats:
        history[stat] = pd.to_numeric(history[stat], errors="coerce")
    history = history.dropna(subset=model.stats)
    recent = history.sort_values(["player_id","round"]).groupby("player_id").tail(3)
    observed = recent.groupby("player_id")["round"].nunique()
    aggregate = recent.groupby("player_id")[model.stats+["fixture_count"]].sum()
    aggregate = aggregate.loc[observed[observed == 3].index]
    features = pd.DataFrame(index=aggregate.index)
    for stat in model.stats:
        features[f"avg_{stat}_3"] = aggregate[stat]/aggregate["fixture_count"]
    return features.reset_index()


def build_live_predictions(model, fetch=fetch_json, *, now=None, pause=0.15):
    data = fetch("bootstrap-static/")
    gameweeks = pd.DataFrame(data["events"])
    if now is None:
        now = pd.Timestamp.now(tz="UTC")
    else:
        now = pd.Timestamp(now)
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        else:
            now = now.tz_convert("UTC")
    gameweeks["deadline_time"] = pd.to_datetime(gameweeks["deadline_time"], utc=True)
    upcoming = gameweeks[gameweeks["deadline_time"] > now].sort_values("deadline_time")
    if upcoming.empty:
        raise ValueError("No future gameweek deadline is currently available.")
    next_gw = int(upcoming.iloc[0]["id"])
    deadline = upcoming.iloc[0]["deadline_time"]
    finished = gameweeks["finished"].eq(True) & gameweeks["id"].lt(next_gw)
    if "data_checked" in gameweeks:
        finished &= gameweeks["data_checked"].eq(True)
    completed = gameweeks.loc[finished,"id"].sort_values().tail(8).astype(int).tolist()

    players = pd.DataFrame(data["elements"])
    teams = pd.DataFrame(data["teams"])
    positions = pd.DataFrame(data["element_types"])
    info = players[["id","web_name","team","element_type","now_cost","status","minutes"]].copy()
    info = info.rename(columns={"id":"player_id","web_name":"player_name","team":"team_id"})
    info["team_name"] = info["team_id"].map(teams.set_index("id")["name"])
    info["position"] = info["element_type"].map(
        positions.set_index("id")["singular_name_short"]
    ).replace({"GKP":"GK"})
    info["price"] = pd.to_numeric(info["now_cost"])/10

    fixtures = pd.DataFrame(fetch("fixtures/"))
    fixtures = fixtures[fixtures["event"].eq(next_gw)].copy()
    schedule = pd.concat([
        pd.DataFrame({"fixture_id":fixtures["id"],"team_id":fixtures["team_h"],
                      "opponent_id":fixtures["team_a"],"was_home":1,
                      "difficulty":fixtures["team_h_difficulty"]}),
        pd.DataFrame({"fixture_id":fixtures["id"],"team_id":fixtures["team_a"],
                      "opponent_id":fixtures["team_h"],"was_home":0,
                      "difficulty":fixtures["team_a_difficulty"]})
    ], ignore_index=True)
    if schedule.empty:
        # A published deadline without assigned fixtures is unusual; avoid treating it as all-blank.
        raise ValueError("The upcoming gameweek has no published fixtures yet.")

    features = recent_features(completed,model,fetch,pause=pause)
    predictions = info.merge(schedule,on="team_id").merge(features,on="player_id",how="left")
    for position in ["GK","DEF","MID","FWD"]:
        predictions[f"pos_{position}"] = predictions["position"].eq(position).astype(int)
    qualified = predictions[model.features].notna().all(axis=1) & predictions["status"].eq("a")
    predictions["predicted_points"] = np.nan
    if qualified.any():
        values = model.predict(predictions.loc[qualified,model.features])
        predictions.loc[qualified,"predicted_points"] = values

    info["fixture_count"] = info["team_id"].map(schedule.groupby("team_id")["fixture_id"].nunique()).fillna(0).astype(int)
    info["predicted_points"] = info["player_id"].map(
        predictions.groupby("player_id")["predicted_points"].sum(min_count=1)
    )
    info.loc[info["fixture_count"].eq(0),"predicted_points"] = 0.0
    info["predicted_points"] = info["predicted_points"].round(2)
    info["prediction_status"] = np.select(
        [info["fixture_count"].eq(0),~info["status"].eq("a"),info["predicted_points"].isna()],
        ["blank_gameweek","not_available","insufficient_history"],
        default="predicted"
    )
    info["gameweek"] = next_gw
    info["generated_at_utc"] = now.isoformat()

    # A widespread malformed response should fall back rather than silently present missing data.
    if len(completed)>=3 and len(info[info.status.eq("a") & info.fixture_count.gt(0)]) and not qualified.any():
        raise ValueError("Recent gameweek statistics are unavailable or do not match the trained model.")
    meta = {
        "gameweek":next_gw, "deadline":deadline.isoformat(),
        "generated_at":now.isoformat(), "completed_gws":completed,
        "model_name":model.name
    }
    return info,meta
