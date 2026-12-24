from pathlib import Path
import io
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import pandas as pd
import streamlit as st

from portable_model import PortableForest
from live import build_live_predictions

from engine import (
    POSITIONS, eligible, load_snapshot, parse_entry_id, validate_squad,
    best_lineup, optimize_squad, transfer_options
)

st.set_page_config(page_title="FPL Intelligence | Matchday Assistant", page_icon="⚽", layout="wide")

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "data" / "processed" / "live_predictions.csv"
MODEL_PATH = ROOT / "models" / "fpl_points_model.npz"

@st.cache_data(ttl=900, show_spinner=False)
def cached_forecast(model_path, model_signature):
    # Cache success and failure so a temporarily blocked API is not hammered.
    try:
        portable = PortableForest(model_path)
        live_df, meta = build_live_predictions(portable)
        validated, _ = load_snapshot(io.StringIO(live_df.to_csv(index=False)))
        return validated, meta, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"

st.title("FPL Intelligence")
st.caption("Independent fantasy football decision support · Random Forest predictions")

with st.sidebar:
    st.header("Prediction data")
    upload = st.file_uploader("Optional: use a saved prediction CSV instead", type=["csv"])
    st.caption("Live forecasts are refreshed on visits and app interactions after the 15-minute shared cache expires. No login or password required.")
    st.divider()
    st.caption("Independent university project, not affiliated with the Premier League. Predictions are estimates.")

source = "snapshot"
live_meta = None
try:
    if upload is not None:
        df, gw = load_snapshot(upload)
        source = "upload"
    elif MODEL_PATH.exists():
        stat = MODEL_PATH.stat()
        with st.spinner("Loading the current FPL gameweek forecast…"):
            refreshed, live_meta, error = cached_forecast(str(MODEL_PATH),(stat.st_mtime_ns,stat.st_size))
        if refreshed is not None:
            df, gw = refreshed, int(live_meta["gameweek"])
            source = "live"
        elif SNAPSHOT.exists():
            df, gw = load_snapshot(SNAPSHOT)
            st.warning("Live refresh is unavailable. Showing the saved CSV fallback; it may be stale. Verify the gameweek before using recommendations.")
            with st.expander("Refresh status"):
                st.text(error)
        else:
            st.error("Live forecast could not be generated, and there is no fallback CSV.")
            with st.expander("Refresh status"):
                st.text(error)
            st.info("Try again after the 15-minute cache expires, or upload a saved prediction CSV in the sidebar.")
            st.stop()
    elif SNAPSHOT.exists():
        df, gw = load_snapshot(SNAPSHOT)
        st.warning("The portable model is missing. Showing the saved prediction CSV only; automatic gameweek refresh is not enabled.")
    else:
        st.info("Add your checked model export to models/fpl_points_model.npz. Optionally copy live_predictions.csv into data/processed/ for fallback.")
        st.code("python export_model.py")
        st.stop()
except (ValueError, OSError, pd.errors.ParserError) as exc:
    st.error(f"Could not load predictions: {exc}")
    st.stop()

pred = eligible(df, require_fixture=True)
snapshot_fingerprint = tuple(pd.util.hash_pandas_object(df, index=True).astype(str))
st.markdown(f"### Gameweek {gw} forecast")
a, b, c = st.columns(3)
a.metric("Players forecast", len(pred))
b.metric("Clubs", pred["team_name"].nunique())
c.metric("Top forecast", f'{pred["predicted_points"].max():.2f}' if not pred.empty else "—")
if source == "live":
    generated = pd.Timestamp(live_meta["generated_at"]).strftime("%d %b %Y %H:%M UTC")
    deadline = pd.Timestamp(live_meta["deadline"]).strftime("%d %b %Y %H:%M UTC")
    st.caption(f"Live forecast generated {generated} · Next deadline {deadline} · Updated on visits after the cache expires.")
    if len(live_meta["completed_gws"]) < 3:
        st.warning("Fewer than three finalized gameweeks are available this season. Some players cannot be forecast until more history is available.")
else:
    st.caption("Saved CSV snapshot, not a current live forecast. Verify injuries, fixture changes and current squad before acting.")

def table_players(players: pd.DataFrame):
    names = {"player_name":"Player","team_name":"Club","position":"Position",
             "price":"Price (£m)","fixture_count":"Fixtures","predicted_points":"Predicted pts","value":"Pts / £m"}
    view = players[[x for x in names if x in players.columns]].rename(columns=names).copy()
    for col in ["Price (£m)", "Predicted pts", "Pts / £m"]:
        if col in view:
            view[col] = view[col].round(2)
    st.dataframe(view, use_container_width=True, hide_index=True)

def lineup_view(squad: pd.DataFrame, lineup):
    if lineup is None:
        st.warning("No legal starting XI with usable forecasts. Check flagged players and consider replacing unavailable players.")
        return
    captain = squad.loc[squad["player_id"] == lineup.captain, "player_name"].iloc[0]
    vice = squad.loc[squad["player_id"] == lineup.vice, "player_name"].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Projected XI + captain", f"{lineup.total:.2f}")
    b.metric("Captain", captain)
    c.metric("Vice-captain", vice)
    xi = squad.set_index("player_id").loc[lineup.starters].reset_index()
    # Preserve roles and show an accessible textual XI.
    xi["Role"] = xi["player_id"].map({lineup.captain:"Captain", lineup.vice:"Vice-captain"}).fillna("Starter")
    view = xi[["Role","player_name","team_name","position","price","predicted_points"]].copy()
    view.columns = ["Role","Player","Club","Position","Price (£m)","Projected pts"]
    st.dataframe(view, hide_index=True, use_container_width=True)
    st.markdown("**Bench**")
    table_players(squad[~squad["player_id"].isin(lineup.starters)])
    st.caption("The captain receives one additional copy of their forecast. No automatic-substitution or chip simulation.")

@st.cache_data(ttl=600, show_spinner=False)
def public_picks(entry_id: int, previous_gw: int):
    url = f"https://fantasy.premierleague.com/api/entry/{entry_id}/event/{previous_gw}/picks/"
    req = Request(url, headers={"User-Agent":"FPL-Intelligence-Educational/1.0","Accept":"application/json"})
    with urlopen(req, timeout=12) as response:
        return json.load(response)

tabs = st.tabs(["Player explorer","My team assistant","Build a squad","How it works"])

with tabs[0]:
    st.subheader("Find your next pick")
    f1, f2, f3 = st.columns(3)
    selected_positions = f1.multiselect("Positions", POSITIONS, default=POSITIONS)
    max_price = f2.number_input("Maximum price (£m)", min_value=3.0, max_value=30.0, value=16.0, step=.1)
    sort_choice = f3.selectbox("Rank by", ["Predicted points","Predicted points per £m"])
    club = st.multiselect("Clubs (optional)", sorted(df["team_name"].unique()))
    candidates = pred[pred["position"].isin(selected_positions) & (pred["price"] <= max_price)]
    if club:
        candidates = candidates[candidates["team_name"].isin(club)]
    ranked = candidates.sort_values(
        "predicted_points" if sort_choice=="Predicted points" else "value",
        ascending=False
    )
    if ranked.empty:
        st.info("No predicted players match these filters.")
    else:
        st.markdown(f"**{len(ranked)} matching players**")
        table_players(ranked.head(60))
        st.download_button("Download filtered predictions", ranked.to_csv(index=False),
                           "fpl_filtered_predictions.csv", "text/csv")

with tabs[1]:
    st.subheader("Your personal squad assistant")
    st.write("Import your public team from the previous gameweek, or select your 15 players manually.")
    with st.form("import_team"):
        entry = st.text_input("FPL team ID or team URL", placeholder="e.g. 123456")
        import_clicked = st.form_submit_button("Import public team", disabled=(gw<=1))
    if gw <= 1:
        st.caption("There is no previous-gameweek public squad for a Gameweek 1 forecast. Select manually.")
    if import_clicked:
        try:
            entry_id = parse_entry_id(entry)
            payload = public_picks(entry_id, gw-1)
            ids = [int(item["element"]) for item in payload["picks"]]
            # Do not silently drop missing players from the predeadline snapshot.
            known = set(df["player_id"])
            missing_ids = [i for i in ids if i not in known]
            if missing_ids:
                st.warning("Some imported players are missing from this prediction snapshot. Manually add replacements.")
            st.session_state["selected_squad_ids"] = [i for i in ids if i in known]
            entry_bank = payload.get("entry_history",{}).get("bank")
            if entry_bank is not None:
                st.session_state["user_bank"] = float(entry_bank)/10
            st.success(f"Imported public GW {gw-1} deadline squad. Edit it if you made new transfers.")
        except (ValueError, KeyError, TypeError, HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            st.warning(f"Could not import that public squad ({type(exc).__name__}). Confirm the ID or select manually.")
    labels = {
        int(row.player_id):f"{row.player_name} · {row.team_name} · {row.position} · £{row.price:.1f}m"
        for row in df.itertuples()
    }
    current_ids = st.session_state.get("selected_squad_ids", [])
    if any(i not in labels for i in current_ids):
        st.session_state["selected_squad_ids"] = [i for i in current_ids if i in labels]
    selected = st.multiselect("Your 15 players", sorted(labels, key=lambda i: labels[i]),
                              format_func=labels.get, max_selections=15, key="selected_squad_ids")
    bank = st.number_input("Bank available (£m)", min_value=0.0, max_value=100.0,
                           value=0.0, step=.1, key="user_bank")
    st.caption("Public picks are a past deadline snapshot, not your private current squad or confirmed selling prices. Check bank and edit your team.")
    squad = df[df["player_id"].isin(selected)].copy()
    errors = validate_squad(squad)
    if errors:
        st.caption(" · ".join(errors))
        if not squad.empty:
            table_players(squad)
    else:
        current = best_lineup(squad)
        lineup_view(squad, current)
        st.divider()
        st.subheader("Compare one transfer")
        outgoing = st.selectbox("Player to sell", sorted(selected, key=lambda i: labels[i]),
                                format_func=labels.get, key="outgoing")
        outgoing_row = squad[squad["player_id"].eq(outgoing)].iloc[0]
        sell_price = st.number_input("Your actual selling price (£m)", min_value=0.0,
                                     max_value=30.0, value=float(outgoing_row["price"]),
                                     step=.1, key=f"sell_{outgoing}")
        st.caption("Defaults to market price for convenience; replace with the selling price shown in your actual FPL team. Assumes one free transfer; subtract any points hit separately.")
        transfer_key = (gw, tuple(sorted(selected)), int(outgoing), float(bank), float(sell_price),
                        snapshot_fingerprint)
        if st.button("Compare transfers", type="primary"):
            with st.spinner("Comparing valid same-position replacements…"):
                opts = transfer_options(df, squad, outgoing, bank, sell_price)
            st.session_state["transfer_result"] = (transfer_key, opts)
        saved = st.session_state.get("transfer_result")
        if saved is not None and saved[0] == transfer_key:
            opts = saved[1]
            if opts.empty:
                st.info("No legal and forecastable replacements found within your budget.")
            else:
                names = {"player_name":"Buy","team_name":"Club","price":"Price (£m)",
                         "predicted_points":"Player pts","new_xi_with_captain":"New XI + captain",
                         "gain":"Gain vs current XI","bank_after":"Bank left (£m)"}
                st.dataframe(opts[list(names)].rename(columns=names).round(2).head(15),
                             hide_index=True, use_container_width=True)
                if current is None:
                    st.caption("Current XI could not be forecast; improvement is unknown.")
                elif opts.iloc[0]["gain"] <= 0:
                    st.info("None of these options improves the modeled starting XI. Consider saving the transfer.")
                else:
                    st.success(f"Best modeled move: {opts.iloc[0]['player_name']} · +{opts.iloc[0]['gain']:.2f} expected XI points before any hit.")

with tabs[2]:
    st.subheader("Build a new 15-player squad")
    st.write("Choose a hypothetical initial squad, starting XI and captain that maximize this gameweek's forecast under the budget.")
    budget = st.number_input("Squad budget (£m)", min_value=60.0, max_value=150.0, value=100.0, step=.1)
    snapshot_key = (gw, float(budget), snapshot_fingerprint)
    if st.button("Optimize squad", type="primary"):
        try:
            with st.spinner("Solving the squad selection problem…"):
                squad, lineup, optimal = optimize_squad(df, budget)
            st.session_state["optimized"] = (snapshot_key, squad, lineup, optimal)
        except ValueError as exc:
            st.error(str(exc))
    saved = st.session_state.get("optimized")
    if saved is not None and saved[0] == snapshot_key:
        _, squad, lineup, optimal = saved
        cost = squad["price_units"].sum()/10
        a, b = st.columns(2)
        a.metric("Squad cost", f"£{cost:.1f}m")
        b.metric("Budget left", f"£{budget-cost:.1f}m")
        if not optimal:
            st.warning("Valid solution found, but the solver did not prove optimality before its time limit.")
        lineup_view(squad, lineup)
        st.download_button("Download suggested squad", squad.to_csv(index=False),
                           f"fpl_suggested_squad_gw{gw}.csv", "text/csv")
    st.caption("Uses 2 GK, 5 DEF, 5 MID, 3 FWD, max 3 per club, a valid starting formation and one captain. One-gameweek objective only, not a wildcard/chip strategy.")

with tabs[3]:
    st.subheader("From research notebook to matchday assistant")
    st.markdown("""
- **Model:** Historical, chronologically tested Random Forest, exported to a portable checked model file.
- **Forecast:** Previous three recorded gameweeks and home/away context. In the current model, opponent strength is not an input.
- **Lineup and transfers:** Maximize projected starting XI points plus the captain multiplier; position, budget and club constraints are enforced.
- **Data:** Public FPL data, refreshed on app visits/interactions after a 15-minute shared cache. If unavailable, the CSV fallback is clearly labeled. Missing predictions are not replaced with zero; actual blank gameweeks can be zero.
- **Privacy:** Imports only a public previous-gameweek squad. No credentials, account changes or automatic transfers.
- **Limitations:** Predictions may be wrong; current prices may differ from sale proceeds, and the snapshot may be stale. No probabilities of starting, bench substitutions, transfer-hit optimization, or long-term chip planning.
""")
