"""Metrics for throughput prediction. All models are evaluated on these metrics.

  regression_metrics()        MAE, RMSE and R^2 between true and predicted
                              throughputs, the last also on the log1p scale.
  validation_selection_key()  how a candidate configuration is ranked on the
                              validation topologies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Column names shared by the training scripts' frames, one row per scan.
LABEL_COL = "label_throughput_mbps"
SCAN_COL = "scan_id"

# ---------------------------------------------------------------------------
# Regression: how close each prediction is to its label
# ---------------------------------------------------------------------------

def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Error of `pred` read as a throughput estimate, on linear and log scales.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    if y.shape != pred.shape:
        raise ValueError(f"label shape {y.shape} does not match prediction shape {pred.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("predictions contain NaN or infinite values")
    if not np.isfinite(y).all():
        raise ValueError("labels contain NaN or infinite values")
        
    resid = y - pred
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ly, lp = np.log1p(np.clip(y, 0, None)), np.log1p(np.clip(pred, 0, None))
    lresid = ly - lp
    lss_tot = float(np.sum((ly - ly.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(resid))),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "r2": float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "r2_log": float(1.0 - np.sum(lresid ** 2) / lss_tot) if lss_tot > 0 else float("nan"),
    }


def validation_selection_key(frame: pd.DataFrame, pred: np.ndarray) -> tuple[float, float]:
    """Score one candidate configuration on validation; smaller sorts better.

    `pred` is a throughput in Mbps per row of `frame`. The first term is the
    mean absolute error, the second breaks ties on the root mean squared error.
    """
    metrics = regression_metrics(frame[LABEL_COL].to_numpy(), pred)
    return metrics["mae"], metrics["rmse"]
