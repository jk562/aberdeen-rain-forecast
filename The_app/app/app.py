from __future__ import annotations

# Add the app's folder to the import path so the supporting modules can be
# found even when the app is started from a different directory.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

# Import the model service first. This avoids a TensorFlow/Keras import issue
# that can occur on macOS with Python 3.13.
import model_service  # noqa: E402

import datetime as dt  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import streamlit as st  # noqa: E402

import data_service  # noqa: E402
from preprocess import PreprocessError  # noqa: E402

st.set_page_config(page_title="Weather Forecast", page_icon="🌧️", layout="centered")

# Build file paths from this script's location, not the current working directory.
APP_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
METRICS_PATH = PROJECT_DIR / "model_metrics.json"

# The model's rain threshold comes from model_info.json.
# Probabilities between that threshold and LIKELY_FROM are shown as "Possible".
LIKELY_FROM = 0.75

# TODO: Save the observed training rain rate in model_info.json and load it
# here, rather than relying on this fallback value.
FALLBACK_BASE_RATE = 70.0


# --------------------------------------------------------------------------- presentation
def deg(value: float | None) -> str:
    """Round a temperature to whole degrees and avoid displaying negative zero."""
    if value is None:
        return "–"
    return f"{int(round(value)) + 0}°"


def level_for(probability: float, threshold: float) -> tuple[str, str]:
    """Choose a simple rain-likelihood label and its display colour."""
    if probability < threshold:
        return "Unlikely", "#8fd6b4"
    if probability < LIKELY_FROM:
        return "Possible", "#ffd37a"
    return "Likely", "#9fd0ff"


def icon_kind(weather_code: int | None, is_day: int = 1) -> str:
    """Return the icon name that matches the WMO weather code."""
    if weather_code is None:
        return "cloud"
    code = int(weather_code)
    if code == 0:
        return "sun" if is_day else "moon"
    if code in (1, 2):
        return "partly" if is_day else "moon"
    if code == 3:
        return "cloud"
    if code in (45, 48):
        return "fog"
    if code in (51, 53, 55, 56, 57):
        return "drizzle"
    if code in (61, 63, 65, 66, 67, 80, 81, 82):
        return "rain"
    if code in (71, 73, 75, 77, 85, 86):
        return "snow"
    if code in (95, 96, 99):
        return "thunder"
    return "cloud"


def icon(kind: str, size: int = 56) -> str:
    """Create an inline SVG weather icon for the dashboard."""
    rays = "".join(
        '<line x1="32" y1="32" x2="{:.1f}" y2="{:.1f}" stroke="#ffe9a8" stroke-width="3" '
        'stroke-linecap="round"/>'.format(32 + 22 * math.cos(a), 32 + 22 * math.sin(a))
        for a in [i * math.pi / 4 for i in range(8)]
    )
    cloud = ('<path d="M18 40h28a9 9 0 0 0 0-18 13 13 0 0 0-25-3 8 8 0 0 0-3 21z" '
             'fill="#eaf2ff" opacity=".96"/>')
    drops = ('<line x1="25" y1="46" x2="22" y2="55" stroke="#9fd0ff" stroke-width="3" stroke-linecap="round"/>'
             '<line x1="34" y1="46" x2="31" y2="57" stroke="#9fd0ff" stroke-width="3" stroke-linecap="round"/>'
             '<line x1="43" y1="46" x2="40" y2="55" stroke="#9fd0ff" stroke-width="3" stroke-linecap="round"/>')
    shapes = {
        "sun": f'<circle cx="32" cy="32" r="12" fill="#ffe9a8"/>{rays}',
        "moon": '<path d="M38 14a19 19 0 1 0 14 31A20 20 0 0 1 38 14z" fill="#e8eefc"/>'
                '<circle cx="48" cy="20" r="1.8" fill="#e8eefc"/>'
                '<circle cx="54" cy="29" r="1.3" fill="#e8eefc"/>',
        "partly": '<circle cx="24" cy="25" r="9" fill="#ffe9a8"/>' + cloud,
        "cloud": cloud,
        "fog": cloud + ''.join(
            f'<line x1="{16 + (i % 2) * 4}" y1="{47 + i * 6}" x2="{48 - (i % 2) * 4}" y2="{47 + i * 6}" '
            f'stroke="#cdd9ec" stroke-width="3" stroke-linecap="round"/>' for i in range(2)),
        "drizzle": cloud + ('<line x1="27" y1="46" x2="25" y2="52" stroke="#bcd9f5" stroke-width="2.5" stroke-linecap="round"/>'
                            '<line x1="37" y1="46" x2="35" y2="52" stroke="#bcd9f5" stroke-width="2.5" stroke-linecap="round"/>'),
        "rain": cloud + drops,
        "snow": cloud + ''.join(
            f'<text x="{22 + i * 10}" y="56" font-size="13" fill="#eaf4ff">*</text>' for i in range(3)),
        "thunder": cloud + '<path d="M33 45l-8 13h7l-3 10 12-15h-7l4-8z" fill="#ffd37a"/>',
    }
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" aria-hidden="true" '
            f'xmlns="http://www.w3.org/2000/svg">{shapes.get(kind, cloud)}</svg>')


def gradient_for(weather_code: int | None, is_day: int) -> str:
    """Choose a page background based on daylight and the weather conditions."""
    if not is_day:
        return "linear-gradient(180deg,#070d1c 0%,#101c36 50%,#1b2a4a 100%)"   # dark navy
    kind = icon_kind(weather_code, is_day=1)
    if kind in ("rain", "drizzle", "thunder", "snow"):
        return "linear-gradient(180deg,#263445 0%,#3b556f 50%,#536f8c 100%)"   # deeper blue-grey
    if kind in ("cloud", "fog"):
        return "linear-gradient(180deg,#43536a 0%,#64788f 50%,#8699ae 100%)"   # grey-blue
    return "linear-gradient(180deg,#1b63b0 0%,#3b8fd6 45%,#79c0f0 100%)"       # bright blue


STYLE_TEMPLATE = """
<style>
  /* Streamlit's own header bar overlaps the page, so hide it and pad the top. */
  header[data-testid="stHeader"] { background: transparent; height: 0; }
  #MainMenu, footer { visibility: hidden; }
  .stApp { background: __GRADIENT__; }
  .block-container { padding-top: 2.6rem; padding-bottom: 3rem; max-width: 520px; }
  .stApp, .stApp p, .stApp span, .stApp div, .stApp label { color: #f4f8ff; }

  /* ---- hero, centred ---- */
  .hero { text-align: center; margin: .2rem 0 .6rem; }
  .hero-place { font-size: clamp(1.9rem, 8vw, 2.5rem); font-weight: 300; line-height: 1.1; }
  .hero-temp { font-size: clamp(4rem, 20vw, 6rem); font-weight: 150; line-height: 1; margin: .1rem 0; }
  .hero-cond { font-size: 1.05rem; opacity: .92; }
  .hero-hl { font-size: 1rem; opacity: .85; }
  .hero-icon { line-height: 0; margin-bottom: -.4rem; }

  /* ---- cards ---- */
  .cards {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: .55rem; margin: 1rem 0;
  }
  .card {
    background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18);
    border-radius: 16px; padding: .8rem .95rem; backdrop-filter: blur(6px);
    min-width: 0;   /* lets long values wrap instead of widening the grid */
  }
  .card-label { font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; opacity: .75; }
  .card-value { font-size: 1.3rem; font-weight: 400; }
  .card-sub { font-size: .76rem; opacity: .78; }

  /* ---- tomorrow ---- */
  .headline {
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22);
    border-radius: 20px; padding: 1.1rem 1.2rem; margin: .8rem 0;
  }
  .headline-label { font-size: .98rem; opacity: .9; }
  .headline-row { display: flex; align-items: baseline; gap: .7rem; flex-wrap: wrap; }
  .headline-prob { font-size: clamp(2.5rem, 12vw, 3.3rem); font-weight: 250; line-height: 1.05; }
  .pill { font-size: .82rem; font-weight: 600; padding: .16rem .66rem; border-radius: 99px; color: #10203a; }
  .base-rate { font-size: .83rem; opacity: .8; }

  /* ---- seven day list ---- */
  .day-row {
    display: flex; align-items: center; gap: .5rem;
    padding: .42rem .1rem; border-bottom: 1px solid rgba(255,255,255,.12);
  }
  .day-name { width: 3.1rem; font-size: .92rem; flex-shrink: 0; }
  .day-icon { width: 34px; flex-shrink: 0; text-align: center; line-height: 1; }
  .day-rain { font-size: .72rem; margin-top: -2px; font-weight: 600; }
  .t-low, .t-high { width: 2.3rem; font-size: .9rem; font-variant-numeric: tabular-nums; flex-shrink: 0; }
  .t-low { text-align: right; opacity: .72; }
  .t-high { text-align: left; font-weight: 500; }
  .range-track {
    flex: 1 1 50px; min-width: 50px; height: 5px;
    background: rgba(255,255,255,.16); border-radius: 99px; position: relative;
  }
  .range-fill {
    position: absolute; height: 5px; border-radius: 99px;
    background: linear-gradient(90deg,#7fb2e8,#ffd9a0);
  }
  .day-cf { width: 5.4rem; text-align: right; font-size: .7rem; color: #c3cedd; flex-shrink: 0; }

  /* ---- hourly strip ---- */
  .strip {
    display: flex; gap: .1rem; overflow-x: auto; padding: .3rem 0 .5rem;
    scrollbar-width: none;                       /* Firefox */
    -webkit-mask-image: linear-gradient(to right, #000 0, #000 88%, transparent 100%);
    mask-image: linear-gradient(to right, #000 0, #000 88%, transparent 100%);
  }
  .strip::-webkit-scrollbar { display: none; }   /* Chrome, Safari */
  .hour { flex: 0 0 auto; width: 3.1rem; text-align: center; font-size: .76rem; }
  .hour-label { opacity: .85; }
  .hour-temp { font-size: .98rem; font-weight: 500; }
  .hour-rain { font-size: .68rem; color: #9fd0ff; min-height: .9rem; }

  .footnote { font-size: .79rem; opacity: .78; line-height: 1.55; }

  @media (max-width: 640px) {
    .day-cf { display: none; }
    .cards { grid-template-columns: repeat(2, 1fr); }
  }
</style>
"""


# --------------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading the model…")
def get_bundle():
    return model_service.load_bundle()


@st.cache_data(ttl=3600, show_spinner="Fetching the latest weather…")
def get_weather():
    return data_service.fetch_live_weather()


@st.cache_data(ttl=3600)
def get_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}


# --------------------------------------------------------------------------- load
try:
    bundle = get_bundle()
except Exception as error:  # noqa: BLE001 - show something useful, not a traceback
    st.error(f"The model could not be loaded: {error}")
    st.stop()

try:
    weather = get_weather()
except data_service.DataUnavailable as error:
    st.error(f"Live weather is unavailable right now: {error}")
    st.caption("Open-Meteo may be rate limiting us. The page caches for an hour; try again shortly.")
    st.stop()

current = weather.current
is_day = int(current.get("is_day", 1) or 0)
st.markdown(STYLE_TEMPLATE.replace("__GRADIENT__",
                                   gradient_for(current.get("weather_code"), is_day)),
            unsafe_allow_html=True)

threshold = bundle.threshold
metrics = get_metrics()
base_rate = metrics.get("training_label_rate_percent", FALLBACK_BASE_RATE)

today = max(weather.daily_features) if weather.daily_features else dt.date.today()
today = min(today, dt.datetime.now(dt.timezone.utc).date())
windows = data_service.build_windows(weather.daily_features, bundle.window_size)
forecast_days = data_service.upcoming_days(windows, today, horizon=7)

probabilities: dict[dt.date, float] = {}
problems: dict[dt.date, str] = {}
for day in forecast_days:
    try:
        probabilities[day] = model_service.predict_probability(bundle, windows[day])
    except (PreprocessError, ValueError) as error:
        problems[day] = str(error)

# --------------------------------------------------------------------------- current
today_outlook = weather.daily_outlook.get(today, {})
today_hl = ""
if today_outlook.get("tmax") is not None and today_outlook.get("tmin") is not None:
    today_hl = (f'<div class="hero-hl">H {deg(today_outlook["tmax"])}  '
                f'L {deg(today_outlook["tmin"])}</div>')

temperature_now = current.get("temperature_2m")
feels_like = current.get("apparent_temperature")
st.markdown(
    f'<div class="hero">'
    f'<div class="hero-icon">{icon(icon_kind(current.get("weather_code"), is_day), size=88)}</div>'
    f'<div class="hero-place">Aberdeen</div>'
    f'<div class="hero-temp">{deg(temperature_now)}</div>'
    f'<div class="hero-cond">{weather.condition}'
    f'{f" · feels like {deg(feels_like)}" if feels_like is not None else ""}</div>'
    f'{today_hl}'
    f'</div>', unsafe_allow_html=True)

change, direction = data_service.pressure_trend(weather)
arrows = {"rising": "↑", "falling": "↓", "steady": "→"}
bearing = current.get("wind_direction_10m")
wind_arrow = (f'<span style="display:inline-block;'
              f'transform:rotate({(float(bearing) + 180) % 360:.0f}deg)">↑</span>'
              if bearing is not None else "")
def _clock(stamp):
    """Convert an ISO date-time to a 24-hour time for display."""
    try:
        return dt.datetime.fromisoformat(stamp).strftime("%H:%M")
    except (TypeError, ValueError):
        return "–"

sunrise_text = _clock(today_outlook.get("sunrise"))
sunset_text = _clock(today_outlook.get("sunset"))
daylight_text = "–"
try:
    daylight = (dt.datetime.fromisoformat(today_outlook["sunset"])
                - dt.datetime.fromisoformat(today_outlook["sunrise"]))
    daylight_text = f"{daylight.seconds // 3600}h {daylight.seconds % 3600 // 60}m of daylight"
except (TypeError, ValueError, KeyError):
    pass

# Explain the feels-like temperature in a short sentence.
feels_sentence = "About the same as the air temperature."
if temperature_now is not None and feels_like is not None:
    gap = feels_like - temperature_now
    if gap <= -1.5:
        feels_sentence = "Wind makes it feel colder."
    elif gap >= 1.5:
        feels_sentence = "Humidity makes it feel warmer."

dew_point = current.get("dew_point_2m")
dew_sentence = (f"The dew point is {deg(dew_point)} right now."
                if dew_point is not None else "Dew point unavailable.")
st.markdown(
    '<div class="cards">'
    f'<div class="card"><div class="card-label">Wind</div>'
    f'<div class="card-value">{current.get("wind_speed_10m", 0):.0f} km/h</div>'
    f'<div class="card-sub">{wind_arrow} from {data_service.compass_point(bearing)}'
    f'{f" ({bearing:.0f}°)" if bearing is not None else ""}</div></div>'
    f'<div class="card"><div class="card-label">Humidity</div>'
    f'<div class="card-value">{current.get("relative_humidity_2m", "–")}%</div>'
    f'<div class="card-sub">{dew_sentence}</div></div>'
    f'<div class="card"><div class="card-label">Pressure</div>'
    f'<div class="card-value">{current.get("pressure_msl", 0):.0f} hPa</div>'
    f'<div class="card-sub">{arrows[direction]} {direction}'
    f'{f" {change:+.1f} hPa / 3h" if change is not None else ""}</div></div>'
    f'<div class="card"><div class="card-label">Sunrise / sunset</div>'
    f'<div class="card-value">{sunrise_text}</div>'
    f'<div class="card-sub">sets {sunset_text} · {daylight_text}</div></div>'
    f'<div class="card"><div class="card-label">Feels like</div>'
    f'<div class="card-value">{deg(feels_like)}</div>'
    f'<div class="card-sub">{feels_sentence}</div></div>'
    '</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- tomorrow
tomorrow = today + dt.timedelta(days=1)
if tomorrow in probabilities:
    probability = probabilities[tomorrow]
    label, colour = level_for(probability, threshold)
    st.markdown(
        f'<div class="headline">'
        f'<div class="headline-label">Chance of any rain (even drizzle) · {tomorrow:%A %d %B}</div>'
        f'<div class="headline-row"><div class="headline-prob">{probability * 100:.0f}%</div>'
        f'<span class="pill" style="background:{colour}">{label}</span></div>'
        f'<div class="base-rate">Aberdeen average: {base_rate:.0f}% of days record some rain</div>'
        f'</div>', unsafe_allow_html=True)
else:
    st.warning("Tomorrow's prediction is not available: "
               + problems.get(tomorrow, "the days of history it needs are incomplete."))

# --------------------------------------------------------------------------- hourly strip
strip = data_service.hourly_strip(weather, hours=24)
if strip:
    st.markdown("### Next 24 hours")
    cells = []
    for entry in strip:
        label = "Now" if entry["is_now"] else f'{entry["time"]:%H}'
        rain = entry["precipitation"] or 0.0
        rain_text = f"{rain:.1f}mm" if rain > 0 else ""
        cells.append(
            f'<div class="hour"><div class="hour-label">{label}</div>'
            f'{icon(icon_kind(entry["code"], is_day=1 if 6 <= entry["time"].hour < 18 else 0), size=24)}'
            f'<div class="hour-temp">{deg(entry["temperature"])}</div>'
            f'<div class="hour-rain">{rain_text}</div></div>')
    st.markdown(f'<div class="strip">{"".join(cells)}</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- seven days
st.markdown("### Next seven days")
if not probabilities:
    st.info("No day currently has a complete window of inputs, so there is nothing to show.")

shown = [day for day in forecast_days if day in probabilities]
# Use the same temperature scale for every day so the bars can be compared.
lows = [weather.daily_outlook.get(d, {}).get("tmin") for d in shown]
highs = [weather.daily_outlook.get(d, {}).get("tmax") for d in shown]
lows = [v for v in lows if v is not None]
highs = [v for v in highs if v is not None]
week_low, week_high = (min(lows), max(highs)) if lows and highs else (0.0, 1.0)
span = max(week_high - week_low, 1.0)

for day in shown:
    probability = probabilities[day]
    label, colour = level_for(probability, threshold)
    outlook = weather.daily_outlook.get(day, {})
    tmin, tmax = outlook.get("tmin"), outlook.get("tmax")
    theirs = weather.open_meteo_rain_probability.get(day)

    if tmin is not None and tmax is not None:
        left = (tmin - week_low) / span * 100
        width = max((tmax - tmin) / span * 100, 4)
        bar = (f'<div class="range-fill" style="left:{left:.0f}%;width:{width:.0f}%"></div>')
        low_text, high_text = deg(tmin), deg(tmax)
    else:
        bar, low_text, high_text = "", "–", "–"

    st.markdown(
        f'<div class="day-row">'
        f'<div class="day-name">{day:%a %d}</div>'
        f'<div class="day-icon">{icon(icon_kind(outlook.get("code")), size=26)}'
        f'<div class="day-rain" style="color:{colour}" title="{label}">'
        f'{probability * 100:.0f}%</div></div>'
        f'<div class="t-low">{low_text}</div>'
        f'<div class="range-track">{bar}</div>'
        f'<div class="t-high">{high_text}</div>'
        f'<div class="day-cf">{f"Open-Meteo {theirs}%" if theirs is not None else ""}</div>'
        f'</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footnote">Coloured rain percentages are our model\'s '
    '(<span style="color:#9fd0ff">blue = likely</span>, '
    '<span style="color:#ffd37a">yellow = possible</span>, '
    '<span style="color:#8fd6b4">green = unlikely</span>). Tomorrow aside, every day is '
    'built from forecast inputs rather than observations.</div>', unsafe_allow_html=True)

with st.expander("How this forecast works"):
    st.markdown(
        f"""
Tomorrow's prediction is the most reliable one: three of its four input days have already
happened. Later days are built entirely from forecast inputs, so they inherit that forecast's
uncertainty as well as the model's.

Each percentage is coloured by the model's confidence band. Its decision
threshold is **{threshold:.2f}**, chosen on the validation set rather than left at 0.5. Below
it we say *Unlikely*; from there to {LIKELY_FROM:.2f} *Possible*; above that *Likely*.

The model was trained to answer "will any rain fall tomorrow", counting even a trace. About
**{base_rate:.0f}%** of Aberdeen days record some rain, so the probabilities sit high by
nature — {base_rate:.0f}% is the climatological starting point, not 50%.

The **Open-Meteo** figure is their own `precipitation_probability_max`, shown for context
only. It is **not the same quantity**: ours is the chance of any measurable rain across the
whole day, theirs is the peak hourly chance of precipitation.

The temperature bar spans this week's range ({deg(week_low)} to {deg(week_high)}), so the
rows can be compared with one another.
""")

# --------------------------------------------------------------------------- provenance
st.markdown("---")
st.markdown(
    f'<div class="footnote">Last updated {weather.fetched_at:%H:%M} GMT on '
    f'{weather.fetched_at:%d %B %Y} · model {bundle.version}, '
    f'input {bundle.window_size}×{len(bundle.features)}, threshold {threshold:.2f} · '
    f'weather data from <a href="https://open-meteo.com/" style="color:#cfe6ff">Open-Meteo</a> '
    f'(CC-BY 4.0).</div>', unsafe_allow_html=True)

with st.expander("Model performance"):
    if not metrics:
        st.warning("model_metrics.json is missing, so performance figures cannot be shown.")
    else:
        cnn = metrics.get("cnn", {})
        always = metrics.get("baselines", {}).get("always_rain", {})
        st.markdown(
            f"**Model {metrics.get('model_version', '?')}** on "
            f"{metrics.get('test_days', '?')} held-out days "
            f"(threshold {metrics.get('threshold', '?')}).")
        left, middle, right = st.columns(3)
        left.metric("Test accuracy", f"{cnn.get('accuracy', float('nan')):.1f}%")
        middle.metric("Rain F1", f"{cnn.get('rain_f1', float('nan')):.3f}")
        right.metric("Rain baseline", f"{always.get('accuracy', float('nan')):.1f}%",
                     delta=f"{cnn.get('accuracy', 0) - always.get('accuracy', 0):+.1f} pts")
        rows = metrics.get("confusion_matrix", {}).get("rows")
        if rows:
            st.markdown("**Confusion matrix** (rows = actual, columns = predicted)")
            st.table({
                "": ["Actually dry", "Actually rainy"],
                "predicted no rain": [rows[0][0], rows[1][0]],
                "predicted rain": [rows[0][1], rows[1][1]],
            })
        st.caption(metrics.get("seed_note", ""))
        st.caption("Baselines are shown because most Aberdeen days are wet: accuracy and rain "
                   "F1 alone would flatter a model that always answered 'rain'.")
