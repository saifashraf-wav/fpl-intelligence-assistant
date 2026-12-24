"""Portable, read-only Random Forest inference. No pickle loading on the server."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


class PortableForest:
    """Load a project-owned NPZ export and evaluate sklearn regression trees."""
    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as bundle:
            if int(bundle["format_version"].item()) != 1:
                raise ValueError("Unsupported model export format.")
            self.name = str(bundle["model_name"].item())
            self.features = bundle["features"].astype(str).tolist()
            self.stats = bundle["stats"].astype(str).tolist()
            self.lookback = int(bundle["lookback"].item())
            self.roots = bundle["roots"].astype(np.int64)
            self.left = bundle["left"].astype(np.int64)
            self.right = bundle["right"].astype(np.int64)
            self.feature = bundle["feature"].astype(np.int64)
            self.threshold = bundle["threshold"].astype(np.float64)
            self.value = bundle["value"].astype(np.float64)
        expected = {f"avg_{stat}_3" for stat in self.stats} | {
            "pos_GK", "pos_DEF", "pos_MID", "pos_FWD", "was_home"
        }
        if self.lookback != 3 or len(set(self.features)) != len(self.features) or set(self.features) != expected:
            raise ValueError("The model does not match the Phase 9 feature schema.")
        n = len(self.feature)
        if n == 0 or n > 5_000_000 or not self.roots.size:
            raise ValueError("The model has an invalid number of nodes.")
        if any(arr.ndim != 1 or len(arr) != n for arr in [self.left,self.right,self.threshold,self.value]):
            raise ValueError("Inconsistent tree arrays.")
        if self.roots.ndim != 1 or (self.roots<0).any() or (self.roots>=n).any():
            raise ValueError("Invalid tree roots.")
        internal = self.feature >= 0
        leaf = ~internal
        if (self.feature[internal] >= len(self.features)).any():
            raise ValueError("Tree refers to an unknown feature.")
        if ((self.left[internal]<0)|(self.left[internal]>=n)|
            (self.right[internal]<0)|(self.right[internal]>=n)).any():
            raise ValueError("Invalid tree child index.")
        if (self.left[leaf]!=-1).any() or (self.right[leaf]!=-1).any():
            raise ValueError("Invalid leaf node.")
        if not np.isfinite(self.value).all() or not np.isfinite(self.threshold).all():
            raise ValueError("Model contains non-finite values.")

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = frame[self.features].to_numpy(dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Missing prediction input.")
        total = np.zeros(len(matrix), dtype=np.float64)
        if not len(matrix):
            return total
        row_ids = np.arange(len(matrix))
        for root in self.roots:
            node = np.full(len(matrix), root, dtype=np.int64)
            for _ in range(128):
                feature = self.feature[node]
                active = feature >= 0
                if not active.any():
                    break
                here = node[active]
                go_left = matrix[row_ids[active], feature[active]] <= self.threshold[here]
                node[active] = np.where(go_left, self.left[here], self.right[here])
            else:
                raise ValueError("Tree traversal did not terminate.")
            total += self.value[node]
        return total / len(self.roots)
