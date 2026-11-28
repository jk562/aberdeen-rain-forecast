from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


class PreprocessError(ValueError):
    """Raised when a window is unusable: wrong size, missing features, or bad numbers."""


def prepare_input(
    raw_rows: Sequence[Mapping[str, float]],
    feature_order: Sequence[str],
    scaler,
    zeroed_features: Sequence[str] = (),
) -> np.ndarray:
    """
    raw_rows:         one dict of raw feature values per day, oldest first; the LAST row is
                      the forecast day.
    feature_order:    feature names in the order the model expects (from model_info.json).
    scaler:           the StandardScaler fitted during training.
    zeroed_features:  features to set to 0 on the forecast day only.

    Returns an array of shape (1, len(raw_rows), len(feature_order)), scaled, float32.
    """
    if not raw_rows:
        raise PreprocessError("no days supplied")

    missing = sorted({name for row in raw_rows for name in feature_order if name not in row})
    if missing:
        raise PreprocessError(f"days are missing features: {missing}")

    window = np.array(
        [[float(row[name]) for name in feature_order] for row in raw_rows],
        dtype=np.float32,
    )

    if not np.all(np.isfinite(window)):
        bad = [feature_order[i] for i in np.unique(np.argwhere(~np.isfinite(window))[:, 1])]
        raise PreprocessError(f"features contain NaN or infinity: {bad}")

    # Zero the forecast day's precipitation BEFORE scaling, which is what training did.
    if zeroed_features:
        indices = [feature_order.index(name) for name in zeroed_features if name in feature_order]
        window[-1, indices] = 0.0

    expected = getattr(scaler, "n_features_in_", window.shape[1])
    if expected != window.shape[1]:
        raise PreprocessError(
            f"the scaler expects {expected} features but the window has {window.shape[1]}; "
            "the feature list and the saved scaler do not match"
        )

    scaled = scaler.transform(window).astype(np.float32)
    return scaled[np.newaxis, ...]


def sanity_check_row(row: Mapping[str, float]) -> list[str]:
    """Return human-readable complaints about physically impossible values. Empty = fine."""
    problems = []
    limits = {
        "pres_min": (850.0, 1100.0),
        "pres_max": (850.0, 1100.0),
        "rh_max": (0.0, 100.0),
        "precip_sum": (0.0, 500.0),
        "precip_hours": (0.0, 24.0),
        "wind_max": (0.0, 300.0),
        "gust_max": (0.0, 400.0),
        "sun_dur": (0.0, 86400.0),
    }
    for name, (low, high) in limits.items():
        if name in row:
            value = row[name]
            if value is None or math.isnan(value) or not (low <= value <= high):
                problems.append(f"{name}={value} outside the plausible range {low}..{high}")
    return problems
