import io
import unittest
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import (load_snapshot, optimize_squad, best_lineup,
                    transfer_options, validate_squad, parse_entry_id, SQUAD_COUNTS)


def sample():
    rows = []
    for p, count in {"GK": 7, "DEF": 12, "MID": 12, "FWD": 9}.items():
        for j in range(count):
            i = len(rows)+1
            rows.append(dict(player_id=i, player_name=f"Synthetic {p} {j}",
                             team_name=f"Club {i%10}", position=p, price=4.0+(j%6)*.5,
                             status="a", predicted_points=2+j*.25, fixture_count=1, gameweek=17))
    return load_snapshot(io.StringIO(pd.DataFrame(rows).to_csv(index=False)))[0]


class EngineTest(unittest.TestCase):
    def test_optimizer(self):
        df = sample()
        squad, xi, optimal = optimize_squad(df, 100)
        self.assertEqual(validate_squad(squad), [])
        self.assertEqual(len(xi.starters), 11)
        self.assertEqual(squad["position"].value_counts().to_dict(), SQUAD_COUNTS)
        self.assertLessEqual(squad.price_units.sum(), 1000)
        self.assertIn(xi.captain, xi.starters)
        self.assertIn(xi.vice, xi.starters)
        self.assertNotEqual(xi.captain, xi.vice)
        self.assertEqual(xi.total, best_lineup(squad).total)

    def test_transfers(self):
        df = sample()
        squad, xi, _ = optimize_squad(df, 90)
        outgoing = int(squad.iloc[0].player_id)
        sale = float(squad.iloc[0].price)
        options = transfer_options(df, squad, outgoing, 2, sale)
        self.assertGreater(len(options), 0)
        remaining = squad[squad.player_id != outgoing]
        for row in options.itertuples():
            incoming = df[df.player_id == row.player_id]
            self.assertEqual(validate_squad(pd.concat([remaining, incoming])), [])
            self.assertGreaterEqual(row.bank_after, 0)
            self.assertAlmostEqual(row.gain, row.new_xi_with_captain-xi.total)

    def test_missing_predictions(self):
        df = sample()
        df.loc[df.position.eq("GK"), "predicted_points"] = float("nan")
        with self.assertRaises(ValueError):
            optimize_squad(df, 100)

    def test_parse_id(self):
        self.assertEqual(parse_entry_id("123"), 123)
        self.assertEqual(parse_entry_id("https://fantasy.premierleague.com/entry/456/history"), 456)
        self.assertRaises(ValueError, parse_entry_id, "not-an-id")

    def test_bad_snapshot(self):
        with self.assertRaises(ValueError):
            load_snapshot(io.StringIO("x,y\n1,2"))

if __name__ == "__main__":
    unittest.main()
