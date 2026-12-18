from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y_true, y_pred) -> dict:
    err = np.asarray(y_pred) - np.asarray(y_true)
    abs_err = np.abs(err)
    return {
        "mae_min": float(abs_err.mean()),
        "mape": float((abs_err / np.asarray(y_true)).mean()),
        "p90_abs_error_min": float(np.percentile(abs_err, 90)),
        # bias < 0 means we under-estimate ETAs -> customers get annoyed and cancel
        "bias_min": float(err.mean()),
    }


def sliced_metrics(df: pd.DataFrame, y_true_col: str, y_pred_col: str, by: str) -> pd.DataFrame:
    rows = []
    for key, part in df.groupby(by):
        rows.append({by: key, "n": len(part), **metrics(part[y_true_col], part[y_pred_col])})
    return pd.DataFrame(rows).set_index(by)
