"""Run once in the SAME trusted Python environment used to train the model."""
from __future__ import annotations
import argparse
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from portable_model import PortableForest


def export_model(source: Path, output: Path) -> None:
    # Never load a joblib file received from an unknown person or web upload.
    bundle = joblib.load(source)
    model = bundle["model"]
    if not isinstance(model, RandomForestRegressor) or model.n_outputs_ != 1:
        raise ValueError("This export requires the single-output Random Forest saved in Phase 9.")
    features = list(bundle["features"])
    stats = list(bundle["stats"])
    if model.n_features_in_ != len(features):
        raise ValueError("Model and feature schema disagree.")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != features:
        raise ValueError("Model feature order disagrees with the export metadata.")
    roots, left, right, feature, threshold, value = [], [], [], [], [], []
    offset = 0
    for estimator in model.estimators_:
        tree = estimator.tree_
        roots.append(offset)
        left.append(np.where(tree.children_left >= 0, tree.children_left+offset, -1))
        right.append(np.where(tree.children_right >= 0, tree.children_right+offset, -1))
        feature.append(tree.feature)
        threshold.append(tree.threshold)
        value.append(tree.value[:, 0, 0])
        offset += tree.node_count
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".npz", dir=output.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        np.savez_compressed(
            temp_path,
            format_version=np.array(1, dtype=np.int32),
            model_name=np.array(bundle["model_name"]),
            features=np.asarray(features, dtype=str),
            stats=np.asarray(stats, dtype=str),
            lookback=np.array(bundle["lookback_gameweeks"], dtype=np.int32),
            roots=np.asarray(roots, dtype=np.int32),
            left=np.concatenate(left).astype(np.int32),
            right=np.concatenate(right).astype(np.int32),
            feature=np.concatenate(feature).astype(np.int32),
            threshold=np.concatenate(threshold),
            value=np.concatenate(value),
        )
        portable = PortableForest(temp_path)
        rng = np.random.default_rng(42)
        probe = pd.DataFrame(rng.uniform(0, 10, size=(256,len(features))), columns=features)
        for p in ["GK","DEF","MID","FWD"]:
            probe[f"pos_{p}"] = 0
        for i in range(len(probe)):
            probe.loc[i, f"pos_{['GK','DEF','MID','FWD'][i%4]}"] = 1
        probe["was_home"] = rng.integers(0,2,len(probe))
        if "avg_minutes_3" in probe:
            probe["avg_minutes_3"] = rng.uniform(0,90,len(probe))
        original = model.predict(probe)
        exported = portable.predict(probe)
        max_diff = float(np.max(np.abs(original-exported)))
        if not np.allclose(original, exported, rtol=1e-10, atol=1e-10):
            raise ValueError(f"Export validation failed: max difference {max_diff}.")
        temp_path.replace(output)
        print(f"Portable model saved: {output}")
        print(f"Parity check passed on {len(probe)} feature rows; max difference: {max_diff:.12g}")
    finally:
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("models/fpl_points_model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("models/fpl_points_model.npz"))
    args = parser.parse_args()
    export_model(args.source, args.output)
