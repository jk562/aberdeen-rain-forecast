# Weather Forecast

A Streamlit app that predicts whether it will rain tomorrow in Aberdeen, using a 1D CNN
trained on weather data we collected ourselves from Open-Meteo.

**Live app:** _(paste the Streamlit Community Cloud URL here once deployed)_

CS5079 Applied Artificial Intelligence, Assessment 1, Task 1 — University of Aberdeen.

## What the model does

A 1D convolutional network reads a four-day window of 42 daily weather features and outputs
the probability of measurable rain on the final day. The first three days are observed
history; the fourth is Open-Meteo's forecast for that day, with its precipitation fields
removed. The network therefore post-processes a numerical weather forecast into a calibrated
local rain probability — the approach known as Model Output Statistics — rather than
forecasting from history alone.

Held-out test performance (541 days, threshold 0.39 chosen on the validation set):

| model | accuracy | rain F1 | balanced acc | ROC-AUC |
|---|---|---|---|---|
| Baseline: always rain | 74.31 | 0.853 | 50.00 | – |
| Baseline: same as today | 73.20 | 0.820 | 64.79 | – |
| **CNN** | **81.70** | **0.882** | 71.68 | 88.13 |
| LSTM | 81.89 | 0.878 | 76.04 | 87.64 |

Roughly 82% accuracy; across five random seeds the spread is about ±1%. Baselines are shown
because most Aberdeen days are wet, so accuracy and rain F1 alone would flatter a model that
always answered "rain".

## Layout

```
app/
  app.py            Streamlit UI
  features.py       builds the 42 daily features from hourly records
  preprocess.py     assembles and scales the (1, 4, 42) model input
  data_service.py   Open-Meteo fetch and window assembly
  model_service.py  loads the model, predicts, self-checks
  test_pipeline.py  pre-deploy gate (golden + live + bad-input tests)
model_v3/
  weather_model.keras, scaler.pkl, model_info.json, golden_samples.json
cnn_final 1.ipynb   training notebook (data collection, CNN, LSTM, export, golden test)
```

All four files in `model_v3/` come from a single training run and must never be mixed
between runs.

## Running locally

```bash
pip install -r requirements.txt
python app/test_pipeline.py      # must print ALL CHECKS PASSED
streamlit run app/app.py
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (public, or private with Cloud granted access).
2. At https://share.streamlit.io choose **New app**, pick the repo and branch.
3. Set **Main file path** to `app/app.py`.
4. Set the Python version to **3.13** under *Advanced settings*.
5. Deploy. `requirements.txt` in the repository root pins the exact versions the model was
   trained with.

## Before changing anything

`python app/test_pipeline.py` must pass. It pushes five stored "golden" windows through the
app's own preprocessing and compares against the probabilities the notebook produced; a
mismatch above 0.001 means the app and the model have drifted apart. The library versions in
`requirements.txt` are pinned for the same reason — `scaler.pkl` was created by
scikit-learn 1.8.0 and loading it under another version is not guaranteed to be identical.

Two details that are easy to get wrong when rebuilding the features:

- Weather data must be requested with `timezone=GMT`. Training used GMT all year, so
  `Europe/London` would shift every summer day boundary by an hour.
- Wind must be averaged as a vector (`u`, `v` components), never as degrees — 350° and 10°
  average to 180°, which points the wrong way.

## Credits

- **Weather data:** [Open-Meteo](https://open-meteo.com/) — forecast API for live inputs,
  historical forecast API for training features, ERA5 archive API for observed labels.
  Free for non-commercial use, data licensed CC-BY 4.0. No API key required.
- **Open-source libraries:** TensorFlow/Keras (Apache 2.0), scikit-learn (BSD-3-Clause),
  NumPy (BSD-3-Clause), pandas (BSD-3-Clause), joblib (BSD-3-Clause),
  Streamlit (Apache 2.0), Matplotlib (PSF-based licence).
- Weather icons are our own inline SVG.
