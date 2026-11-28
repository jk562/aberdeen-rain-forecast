from __future__ import annotations

import datetime as dt
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import model_service                      # imports tensorflow first, deliberately
import data_service
from preprocess import PreprocessError

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(("  PASS  " if condition else "  FAIL  ") + message)
    if not condition:
        FAILURES.append(message)


def golden_test(bundle) -> None:
    print("\n[1] Golden test - app preprocessing vs the notebook")
    rows = model_service.verify_against_golden(bundle)
    check(len(rows) > 0, f"{len(rows)} golden samples loaded")
    for name, expected, got, passed in rows:
        check(passed, f"{name}: expected {expected:.6f}, got {got:.6f}, diff {abs(expected-got):.2e}")


def live_test(bundle) -> None:
    print("\n[2] Live test - real Open-Meteo data through the whole pipeline")
    weather = data_service.fetch_live_weather()
    check(bool(weather.daily_features), f"{len(weather.daily_features)} complete days built from hourly data")

    missing = [f for f in bundle.features
               if weather.daily_features and f not in next(iter(weather.daily_features.values()))]
    check(not missing, f"all {len(bundle.features)} model features present (missing: {missing[:3]})")

    windows = data_service.build_windows(weather.daily_features, bundle.window_size)
    today = min(max(weather.daily_features), dt.datetime.now(dt.timezone.utc).date())
    upcoming = data_service.upcoming_days(windows, today, horizon=7)
    check(len(upcoming) >= 7, f"{len(upcoming)} of the next 7 days have a complete window")

    print(f"\n  {'day':<12}{'our model':>11}{'open-meteo':>12}")
    for day in upcoming:
        try:
            probability = model_service.predict_probability(bundle, windows[day])
        except (PreprocessError, ValueError) as error:
            check(False, f"{day}: prediction failed - {error}")
            continue
        theirs = weather.open_meteo_rain_probability.get(day)
        print(f"  {day.strftime('%a %d %b'):<12}{probability*100:>10.1f}%"
              f"{(f'{theirs}%' if theirs is not None else '-'):>12}")
        check(0.0 <= probability <= 1.0, f"{day}: probability {probability:.3f} is in range")

    verdict = "RAIN" if list(windows) and upcoming and \
        model_service.predict_probability(bundle, windows[upcoming[0]]) >= bundle.threshold else "DRY"
    print(f"\n  tomorrow's verdict at threshold {bundle.threshold}: {verdict}")


def bad_input_test(bundle) -> None:
    print("\n[3] Bad input is refused rather than guessed at")
    good = [{name: 1.0 for name in bundle.features} for _ in range(bundle.window_size)]

    for description, rows in [
        ("too few days", good[:-1]),
        ("a missing feature", [{k: v for k, v in row.items() if k != bundle.features[0]} for row in good]),
        ("a NaN value", [{**row, bundle.features[0]: float("nan")} for row in good]),
    ]:
        try:
            model_service.predict_probability(bundle, rows)
            check(False, f"{description}: should have raised but returned a number")
        except (PreprocessError, ValueError):
            check(True, f"{description}: rejected")


if __name__ == "__main__":
    bundle = model_service.load_bundle()
    print(f"model {bundle.version} | input {bundle.window_size}x{len(bundle.features)} "
          f"| threshold {bundle.threshold}")
    golden_test(bundle)
    live_test(bundle)
    bad_input_test(bundle)
    print("\n" + ("ALL CHECKS PASSED" if not FAILURES
                  else f"{len(FAILURES)} CHECK(S) FAILED - do not deploy"))
    sys.exit(1 if FAILURES else 0)
