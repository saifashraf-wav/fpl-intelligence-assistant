# FPL Intelligence — Matchday Assistant v2

Independent, read-only fantasy football decision support for a university analytics project. V2 refreshes its forecasts directly from the public FPL API and runs your previously trained Random Forest in the hosted app.

## 1. Export your trained model once

Copy the **trusted file you personally created in Phase 9**, `models/fpl_points_model.joblib`, from your notebook project into this folder's `models/` directory. Open PowerShell in this folder, using the same Python environment that trained the model, then run:

```powershell
python export_model.py
```

The exporter creates `models/fpl_points_model.npz` and checks 256 sample predictions against scikit-learn. It should report that parity passed (difference zero or near floating-point precision). The hosted app only loads the checked NPZ arrays, not a pickle/joblib. Never load a joblib model from an untrusted sender. If the export fails because of sklearn version differences, run it in the original notebook kernel's Python environment. The export script requires sklearn, joblib, NumPy and pandas already installed in that training environment.

## 2. Optional fallback and local run

Copy your Phase 10 `data/processed/live_predictions.csv` into this app at the same relative path. This is optional, but gives you a clearly marked (potentially stale) fallback if the public API is down.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens in your browser. A live success is labeled with the upcoming gameweek, generation timestamp, and deadline. If the model is missing, you can still use a saved CSV; no real model or forecast is bundled in this ZIP.

## 3. Share on Streamlit Community Cloud

1. Create a GitHub repository and upload this folder's contents, including `models/fpl_points_model.npz`, the hidden `.streamlit` directory and `requirements.txt`. Do NOT publish the original joblib, secrets, private files, or training datasets. An optional fallback CSV may be published only if you have permission to redistribute its data.
2. Visit https://share.streamlit.io/ and connect the GitHub account with repository access.
3. Choose **Create app**, select your repository/branch and set the entrypoint to `app.py`.
4. Deploy. Share the URL that the service actually assigns.
5. You no longer need to run Jupyter every gameweek. To retrain the model in the future, rerun your training notebook, export a new NPZ and commit that file.

Official deployment docs: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Automatic refresh behavior

- On first use, and on an app visit/interaction after the 15-minute shared cache expires, request the public bootstrap, fixtures and up to eight recently completed gameweeks.
- Choose the next gameweek by **its actual FPL deadline**, not a seven-day timer. Use finalized historical gameweeks and up to three observed gameweeks per player.
- Run the same saved Random Forest using the Phase 9 feature schema. Sum per-fixture estimates for double gameweeks. Available players with insufficient history have no estimate; blank gameweeks have zero.
- Cache successful responses and error results across sessions to avoid repeated API calls. The fallback snapshot, if available, is labeled stale whenever the live request fails.
- The app runs on demand, not as a 24/7 background scheduler. If an open page is idle, reload or interact with it after the cache expires. Early in a season, fewer than three finalized rounds may result in no forecasts.

## Using the assistant

- **Player explorer:** Filter available forecast players by position, club and virtual FPL price; rank by projected points or projected points per £m.
- **My team assistant:** Import the public squad from the previous gameweek deadline using a team ID or URL containing `/entry/ID/`. Edit players and bank for post-deadline changes; no login or writes. If import is blocked, select the 15 manually.
- **Lineup:** Selects a legal XI and captain to maximize estimated points. No autosub/vice-captain fallback simulation.
- **One transfer:** Select outgoing player and enter bank and actual selling price. Compares same-position replacements and estimated XI + captain gain before any transfer hit.
- **Build a squad:** Optimizes a legal 15-player squad, XI and captain via mixed-integer linear programming. Default £100m budget is for a hypothetical initial squad. A solver timeout can return a valid but not proven optimal solution.

## Caveats

Predictions use recent points/football statistics and home/away, but do not yet model opponent strength, playing-time probabilities, future scoring changes or long-term chips. The bulk API's fixture breakdown is used to match the notebook's historical fixture counts; validate against individual history where needed. The team import is a past deadline snapshot, not private current selections or exact sale proceeds. Confirm availability, actual transfer cost and official FPL rules. This is not the official FPL service.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests use synthetic data and mocked API responses, not real player projections. Export parity integration tests require the same sklearn/joblib packages as your training notebook.
