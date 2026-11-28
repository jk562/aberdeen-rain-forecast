from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime
from typing import Iterable, Mapping

# The hourly variables the 42 features are derived from.
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "pressure_msl",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "vapour_pressure_deficit",
    "sunshine_duration",
]

SYNOPTIC_HOURS = (0, 6, 12, 18)
SYNOPTIC_VARIABLES = (
    "pressure_msl",
    "relative_humidity_2m",
    "temperature_2m",
    "dew_point_2m",
    "cloud_cover",
)

# Training used GMT all year (the archive download carried utc_offset_seconds = 0 and
# reported sunrise at 03:18 on 1 July, which is GMT rather than BST). Requesting
# Europe/London would shift every summer day boundary by an hour.
TIMEZONE = "GMT"


class FeatureError(ValueError):
    """Raised when the hourly data cannot produce a complete, trustworthy day."""


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def daily_features_from_hourly(
    times: Iterable[str],
    series: Mapping[str, list[float | None]],
) -> dict[date, dict[str, float]]:
    """
    Aggregate hourly records into the model's daily features.

    times:  ISO timestamps, e.g. "2026-11-28T13:00", in the timezone named by TIMEZONE.
    series: {hourly_variable: [value per timestamp]}.

    Returns {day: {feature_name: value}} and only includes days with all 24 hours present
    and no missing values, so a partial day can never reach the model.
    """
    times = list(times)
    for name in HOURLY_VARIABLES:
        if name not in series:
            raise FeatureError(f"hourly data is missing the variable {name!r}")
        if len(series[name]) != len(times):
            raise FeatureError(f"variable {name!r} has {len(series[name])} values for {len(times)} timestamps")

    by_day: dict[date, dict[int, dict[str, float]]] = defaultdict(dict)
    for index, stamp in enumerate(times):
        moment = datetime.fromisoformat(stamp)
        row = {}
        for name in HOURLY_VARIABLES:
            value = series[name][index]
            if value is None or (isinstance(value, float) and math.isnan(value)):
                row = None
                break
            row[name] = float(value)
        if row is not None:
            by_day[moment.date()][moment.hour] = row

    features: dict[date, dict[str, float]] = {}
    for day, hours in sorted(by_day.items()):
        if len(hours) != 24:
            continue  # incomplete day: skipped rather than guessed at
        features[day] = _features_for_day(day, hours)
    return features


def _features_for_day(day: date, hours: dict[int, dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}

    for name in SYNOPTIC_VARIABLES:
        for hour in SYNOPTIC_HOURS:
            out[f"{name}_h{hour}"] = hours[hour][name]

    pressures = [hours[h]["pressure_msl"] for h in range(24)]
    out["pres_min"] = min(pressures)
    out["pres_max"] = max(pressures)
    out["pres_range"] = out["pres_max"] - out["pres_min"]
    out["pres_trend"] = out["pressure_msl_h18"] - out["pressure_msl_h0"]

    out["vpd_mean"] = _mean([hours[h]["vapour_pressure_deficit"] for h in range(24)])
    out["rh_max"] = max(hours[h]["relative_humidity_2m"] for h in range(24))

    # Wind is averaged as a vector. Averaging degrees is wrong: 350 and 10 average to 180.
    us, vs = [], []
    for h in range(24):
        speed = hours[h]["wind_speed_10m"]
        radians = math.radians(hours[h]["wind_direction_10m"])
        us.append(-speed * math.sin(radians))
        vs.append(-speed * math.cos(radians))
    out["wind_u"] = _mean(us)
    out["wind_v"] = _mean(vs)
    out["wind_max"] = max(hours[h]["wind_speed_10m"] for h in range(24))
    out["gust_max"] = max(hours[h]["wind_gusts_10m"] for h in range(24))

    precipitation = [hours[h]["precipitation"] for h in range(24)]
    out["precip_sum"] = sum(precipitation)
    out["precip_hours"] = float(sum(1 for value in precipitation if value > 0))
    for first, last, suffix in ((0, 6, "n"), (6, 12, "m"), (12, 18, "a"), (18, 24, "e")):
        out[f"precip_{suffix}"] = sum(precipitation[first:last])

    out["cloud_low"] = _mean([hours[h]["cloud_cover_low"] for h in range(24)])
    out["cloud_mid"] = _mean([hours[h]["cloud_cover_mid"] for h in range(24)])
    out["cloud_high"] = _mean([hours[h]["cloud_cover_high"] for h in range(24)])
    out["sun_dur"] = sum(hours[h]["sunshine_duration"] for h in range(24))

    day_of_year = day.timetuple().tm_yday
    out["doy_sin"] = math.sin(2 * math.pi * day_of_year / 365.25)
    out["doy_cos"] = math.cos(2 * math.pi * day_of_year / 365.25)
    return out
