from __future__ import annotations

import datetime as dt
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from features import HOURLY_VARIABLES, TIMEZONE, FeatureError, daily_features_from_hourly

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

LATITUDE = 57.15
LONGITUDE = -2.10
LOCATION_NAME = "Aberdeen"

PAST_DAYS = 3      # Includes D-2, which is needed for the first prediction window.
FORECAST_DAYS = 8  # Today plus the next seven days.

CURRENT_VARIABLES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "dew_point_2m",         # Used in the humidity card.
    "wind_speed_10m",
    "wind_direction_10m",   # Used to show the wind direction.
    "pressure_msl",         # Used in the pressure card.
    "precipitation",
    "weather_code",         # Controls the weather icon and page background.
    "is_day",               # Used to switch between the day and night backgrounds.
]

# This hourly field is only needed to display the weather icons.
DISPLAY_HOURLY = ["weather_code"]

# Daily values used in the seven-day forecast. They are included in the same API request.
DAILY_VARIABLES = [
    "weather_code",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_probability_max",
    "sunrise",   # Display only.
    "sunset",    # Display only.
]

# WMO weather codes mapped to the descriptions shown in the app.
WMO_DESCRIPTIONS = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Freezing fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light showers", 81: "Showers", 82: "Violent showers",
    85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}


class DataUnavailable(RuntimeError):
    """Raised when the weather API cannot be reached or its response cannot be used."""


@dataclass
class LiveWeather:
    fetched_at: dt.datetime
    current: dict
    hourly_times: list[str]
    hourly: dict
    daily_features: dict = field(default_factory=dict)
    open_meteo_rain_probability: dict = field(default_factory=dict)
    daily_outlook: dict = field(default_factory=dict)  # {date: {code, tmax, tmin}}

    @property
    def condition(self) -> str:
        return WMO_DESCRIPTIONS.get(int(self.current.get("weather_code", -1)), "Unknown")


def _request(params: dict) -> dict:
    """Send a request to Open-Meteo and return its JSON response."""
    query = urllib.parse.urlencode(params, doseq=True)
    url = f"{FORECAST_URL}?{query}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        raise DataUnavailable(f"Open-Meteo returned HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise DataUnavailable(f"could not reach Open-Meteo: {error}") from error
    except json.JSONDecodeError as error:
        raise DataUnavailable("Open-Meteo returned a response that was not JSON") from error

    if isinstance(payload, dict) and payload.get("error"):
        raise DataUnavailable(f"Open-Meteo error: {payload.get('reason', 'unknown')}")

    return payload


def fetch_live_weather(latitude: float = LATITUDE, longitude: float = LONGITUDE) -> LiveWeather:
    """Fetch current conditions, hourly data and the daily forecast in one request."""
    payload = _request({
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES + DISPLAY_HOURLY),
        "current": ",".join(CURRENT_VARIABLES),
        "daily": ",".join(DAILY_VARIABLES),
        "past_days": PAST_DAYS,
        "forecast_days": FORECAST_DAYS,
        # Keep this in line with the training data, which used GMT throughout the year.
        # Using Europe/London would shift the daily boundaries during summer.
        "timezone": TIMEZONE,
    })

    for key in ("hourly", "current"):
        if key not in payload:
            raise DataUnavailable(f"the response has no {key!r} section")

    hourly = payload["hourly"]
    times = hourly.get("time")
    if not times:
        raise DataUnavailable("the response contains no hourly timestamps")

    try:
        daily_features = daily_features_from_hourly(times, hourly)
    except FeatureError as error:
        raise DataUnavailable(f"hourly data unusable: {error}") from error

    probabilities = {}
    outlook = {}
    daily = payload.get("daily") or {}
    daily_times = daily.get("time", [])

    for index, day_text in enumerate(daily_times):
        day = dt.date.fromisoformat(day_text)

        def at(name):
            values = daily.get(name) or []
            return values[index] if index < len(values) else None

        probability = at("precipitation_probability_max")
        if probability is not None:
            probabilities[day] = int(probability)

        outlook[day] = {
            "code": at("weather_code"),
            "tmax": at("temperature_2m_max"),
            "tmin": at("temperature_2m_min"),
            "sunrise": at("sunrise"),
            "sunset": at("sunset"),
        }

    return LiveWeather(
        fetched_at=dt.datetime.now(dt.timezone.utc),
        current=payload["current"],
        hourly_times=times,
        hourly=hourly,
        daily_features=daily_features,
        open_meteo_rain_probability=probabilities,
        daily_outlook=outlook,
    )


def build_windows(daily_features: dict, window_size: int) -> dict:
    """
    Build an input window for each target day with enough data available.

    For a window size of four, a prediction for day T uses [T-3, T-2, T-1, T].
    This gives the model three days of history and the forecast data for day T.
    Days with missing input data are skipped rather than filled with estimated values.
    """
    available = sorted(daily_features)
    windows = {}

    for target in available:
        needed = [
            target - dt.timedelta(days=offset)
            for offset in range(window_size - 1, -1, -1)
        ]
        if all(day in daily_features for day in needed):
            windows[target] = [daily_features[day] for day in needed]

    return windows


def upcoming_days(windows: dict, today: dt.date, horizon: int = 7) -> list[dt.date]:
    """Return the next few days that have a complete input window, starting tomorrow."""
    return [
        day for day in sorted(windows)
        if today < day <= today + dt.timedelta(days=horizon)
    ]


def hourly_strip(weather: LiveWeather, hours: int = 24) -> list[dict]:
    """
    Get the next set of hourly readings, starting with the current hour.

    The first reading is labelled "Now". Each entry also includes a weather code
    so the app can display the matching icon.
    """
    now = dt.datetime.now(dt.timezone.utc).replace(
        tzinfo=None, minute=0, second=0, microsecond=0
    )
    codes = weather.hourly.get("weather_code") or []
    out: list[dict] = []

    for index, stamp in enumerate(weather.hourly_times):
        moment = dt.datetime.fromisoformat(stamp)
        if moment < now:
            continue

        out.append({
            "time": moment,
            "is_now": not out,  # The first reading kept is treated as the current hour.
            "temperature": weather.hourly["temperature_2m"][index],
            "precipitation": weather.hourly["precipitation"][index],
            "code": codes[index] if index < len(codes) else None,
        })

        if len(out) >= hours:
            break

    return out


COMPASS_POINTS = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"
)


def compass_point(degrees: float | None) -> str:
    """Convert a wind direction in degrees into one of the 16 compass points."""
    if degrees is None:
        return "–"
    return COMPASS_POINTS[int((float(degrees) % 360) / 22.5 + 0.5) % 16]


def pressure_trend(weather: LiveWeather, hours_back: int = 3) -> tuple[float | None, str]:
    """
    Compare the current sea-level pressure with the reading from a few hours earlier.

    The earlier value is taken from the hourly data already downloaded. The function
    returns the pressure change in hPa and a label: "rising", "falling" or "steady".
    A change of less than 0.5 hPa over three hours is treated as steady.
    """
    now = dt.datetime.now(dt.timezone.utc).replace(
        tzinfo=None, minute=0, second=0, microsecond=0
    )
    series = weather.hourly.get("pressure_msl") or []
    times = weather.hourly_times

    def value_at(moment):
        key = moment.strftime("%Y-%m-%dT%H:%M")
        if key in times:
            candidate = series[times.index(key)]
            if candidate is not None:
                return float(candidate)
        return None

    current = weather.current.get("pressure_msl")
    current = float(current) if current is not None else value_at(now)
    earlier = value_at(now - dt.timedelta(hours=hours_back))

    if current is None or earlier is None:
        return None, "steady"

    change = current - earlier
    if change >= 0.5:
        return change, "rising"
    if change <= -0.5:
        return change, "falling"
    return change, "steady"
