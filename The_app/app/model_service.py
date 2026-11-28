from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass
from typing import Mapping, Sequence

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# tensorflow must be imported before pandas on macOS / Python 3.13 with TF 2.21, otherwise
# Keras deadlocks. Streamlit imports pandas itself, so we import tensorflow first here and
# model_service is imported before anything else in app.py.
import tensorflow as tf  # noqa: E402  (import order is deliberate)
import joblib  # noqa: E402
import numpy as np  # noqa: E402

from preprocess import prepare_input  # noqa: E402

MODEL_DIR = pathlib.Path(os.environ.get("MODEL_DIR", pathlib.Path(__file__).parent.parent / "model_v3"))


@dataclass(frozen=True)
class ModelBundle:
    model: object
    scaler: object
    info: dict

    @property
    def features(self) -> list[str]:
        return list(self.info["features"])

    @property
    def window_size(self) -> int:
        return int(self.info["window_size"])

    @property
    def threshold(self) -> float:
        return float(self.info.get("threshold", 0.5))

    @property
    def zeroed_features(self) -> list[str]:
        return list(self.info.get("zeroed_features_on_forecast_day", []))

    @property
    def version(self) -> str:
        return str(self.info.get("model_version", "unknown"))


def load_bundle(model_dir: pathlib.Path | None = None) -> ModelBundle:
    """Read the model, scaler and metadata from disk. Call once and cache."""
    directory = pathlib.Path(model_dir or MODEL_DIR)
    for name in ("weather_model.keras", "scaler.pkl", "model_info.json"):
        if not (directory / name).exists():
            raise FileNotFoundError(f"{name} is missing from {directory}")

    info = json.loads((directory / "model_info.json").read_text())
    model = tf.keras.models.load_model(directory / "weather_model.keras")
    scaler = joblib.load(directory / "scaler.pkl")

    expected = (info["window_size"], len(info["features"]))
    actual = tuple(model.input_shape[1:])
    if actual != expected:
        raise ValueError(
            f"model_info.json describes input {expected} but the saved model takes {actual}; "
            "these files are not from the same run"
        )
    return ModelBundle(model=model, scaler=scaler, info=info)


def predict_probability(bundle: ModelBundle, days: Sequence[Mapping[str, float]]) -> float:
    """
    days: raw feature dicts, oldest first, exactly `bundle.window_size` of them. The last one
          is the forecast day.
    Returns the probability of rain on the day AFTER the first three, i.e. the final day.
    """
    if len(days) != bundle.window_size:
        raise ValueError(f"expected {bundle.window_size} days, got {len(days)}")
    prepared = prepare_input(days, bundle.features, bundle.scaler, bundle.zeroed_features)
    return float(np.ravel(bundle.model.predict(prepared, verbose=0))[0])


def verify_against_golden(bundle: ModelBundle, golden_path: pathlib.Path | None = None,
                          tolerance: float = 1e-3) -> list[tuple[str, float, float, bool]]:
    """
    Re-run the golden samples through this exact code path. Returns one row per sample:
    (id, expected, got, passed). Used by the app's health check so a mismatched model
    cannot silently serve predictions.
    """
    path = pathlib.Path(golden_path or (MODEL_DIR / "golden_samples.json"))
    payload = json.loads(path.read_text())
    rows = []
    for sample in payload["samples"]:
        got = predict_probability(bundle, sample["raw"])
        expected = float(sample["expected_prob"])
        rows.append((sample["id"], expected, got, abs(expected - got) <= tolerance))
    return rows
