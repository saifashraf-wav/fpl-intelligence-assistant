import io
import unittest
from pathlib import Path
import sys
import tempfile
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live import build_live_predictions, recent_features
from engine import load_snapshot
from portable_model import PortableForest
from export_model import export_model
from sklearn.ensemble import RandomForestRegressor

class MockModel:
    name = "Test model"
    stats = ["total_points","minutes"]
    features = ["avg_total_points_3","avg_minutes_3","pos_GK","pos_DEF","pos_MID","pos_FWD","was_home"]
    def predict(self, frame):
        return frame["avg_total_points_3"].to_numpy()+frame["was_home"].to_numpy()


def mock_fetcher():
    calls = []
    bootstrap = {
        "events":[
            {"id":i,"deadline_time":f"2026-01-{i:02}T10:00:00Z",
             "finished":i<=4,"data_checked":i<=4}
            for i in range(1,7)
        ],
        "elements":[
            {"id":1,"web_name":"Regular","team":1,"element_type":3,"now_cost":75,"status":"a","minutes":360},
            {"id":2,"web_name":"Blank","team":2,"element_type":2,"now_cost":45,"status":"a","minutes":360},
            {"id":3,"web_name":"Unavailable","team":3,"element_type":4,"now_cost":65,"status":"i","minutes":270},
            {"id":4,"web_name":"New","team":4,"element_type":1,"now_cost":40,"status":"a","minutes":90},
        ],
        "teams":[{"id":i,"name":f"Club {i}"} for i in range(1,5)],
        "element_types":[{"id":i,"singular_name_short":p} for i,p in enumerate(["GKP","DEF","MID","FWD"],1)]
    }
    fixtures = [
        {"id":50,"event":5,"team_h":1,"team_a":3,"team_h_difficulty":2,"team_a_difficulty":4},
        {"id":51,"event":5,"team_h":4,"team_a":1,"team_h_difficulty":3,"team_a_difficulty":3},
        {"id":60,"event":6,"team_h":2,"team_a":1,"team_h_difficulty":3,"team_a_difficulty":3},
        {"id":30,"event":3,"team_h":1,"team_a":2,"team_h_difficulty":3,"team_a_difficulty":3}
    ]
    def fetch(endpoint):
        calls.append(endpoint)
        if endpoint=="bootstrap-static/": return bootstrap
        if endpoint=="fixtures/": return fixtures
        if endpoint.startswith("event/"):
            gw=int(endpoint.split("/")[1])
            elements=[]
            for player_id in [1,2,3,4]:
                if player_id==4 and gw!=4:
                    continue
                count=2 if player_id==1 and gw==2 else 1
                pts={1:2,2:6,3:4,4:8}.get(gw,99)
                elements.append({"id":player_id,"stats":{"total_points":pts,"minutes":90*count},
                                 "explain":[{"fixture":gw*100+j} for j in range(count)]})
            return {"elements":elements}
        raise AssertionError(endpoint)
    return fetch,calls


class LiveTests(unittest.TestCase):
    def test_next_gameweek_double_blank_unavailable_and_missing(self):
        fetch,calls=mock_fetcher()
        df,meta=build_live_predictions(MockModel(),fetch,now="2026-01-04T12:00:00Z",pause=0)
        self.assertEqual(meta["gameweek"],5)
        self.assertEqual(meta["completed_gws"],[1,2,3,4])
        self.assertNotIn("event/5/live/",calls)
        df=df.set_index("player_id")
        self.assertEqual(df.loc[1,"fixture_count"],2)
        self.assertAlmostEqual(df.loc[1,"predicted_points"],10.0)
        self.assertEqual(df.loc[2,"predicted_points"],0)
        self.assertEqual(df.loc[2,"prediction_status"],"blank_gameweek")
        self.assertTrue(pd.isna(df.loc[3,"predicted_points"]))
        self.assertEqual(df.loc[3,"prediction_status"],"not_available")
        self.assertTrue(pd.isna(df.loc[4,"predicted_points"]))
        self.assertEqual(df.loc[4,"prediction_status"],"insufficient_history")
        normalized,gw=load_snapshot(io.StringIO(df.reset_index().to_csv(index=False)))
        self.assertEqual(gw,5)
        self.assertEqual(len(normalized),4)

    def test_moves_to_next_deadline_without_using_unfinished_gameweek(self):
        fetch,calls=mock_fetcher()
        df,meta=build_live_predictions(MockModel(),fetch,now="2026-01-05T12:00:00Z",pause=0)
        self.assertEqual(meta["gameweek"],6)
        self.assertNotIn("event/5/live/",calls)
        self.assertEqual(df.loc[df.player_id.eq(1),"fixture_count"].iloc[0],1)

    def test_early_season_no_fabricated_forecasts(self):
        fetch,_=mock_fetcher()
        df,_=build_live_predictions(MockModel(),fetch,now="2026-01-02T12:00:00Z",pause=0)
        self.assertTrue(df.loc[df.fixture_count.gt(0),"predicted_points"].isna().all())
        self.assertEqual(len(recent_features([],MockModel(),fetch,pause=0)),0)

    def test_end_of_season(self):
        fetch,_=mock_fetcher()
        with self.assertRaisesRegex(ValueError,"No future gameweek"):
            build_live_predictions(MockModel(),fetch,now="2026-01-07T12:00:00Z",pause=0)

    def test_model_export_exact_prediction_parity(self):
        features=MockModel.features
        rng=np.random.default_rng(42)
        X=pd.DataFrame(rng.uniform(0,10,(100,len(features))),columns=features)
        y=rng.uniform(-2,8,100)
        model=RandomForestRegressor(n_estimators=7,max_depth=5,random_state=42).fit(X,y)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"trusted.joblib"
            export=Path(tmp)/"model.npz"
            joblib.dump({"model":model,"model_name":"Random Forest","features":features,
                         "stats":MockModel.stats,"lookback_gameweeks":3},source)
            export_model(source,export)
            loaded=PortableForest(export)
            self.assertTrue(np.allclose(model.predict(X),loaded.predict(X),atol=1e-10,rtol=1e-10))

if __name__ == "__main__":
    unittest.main()
