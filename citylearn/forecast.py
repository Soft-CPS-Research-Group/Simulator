"""On-demand forecasts on the native simulation grid. No per-issue archive."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class ForecastWindow:
    """One site's contiguous deliveries. Missing numeric observations are NaN."""

    steps: np.ndarray
    non_shiftable_kw: np.ndarray
    solar_kw: np.ndarray
    price_per_kwh: np.ndarray
    published_price: np.ndarray


def forecast_window(
    *,
    issue_step: int,
    steps: int,
    non_shiftable_kwh,
    solar_kwh,
    price_per_kwh,
    seconds_per_time_step: float,
    method: str = "daily_persistence",
    persistence_period_seconds: float = 86400,
    price_release_steps=None,
    meter_history_start_step: int = 0,
) -> ForecastWindow:
    """Read one window from aligned, one-dimensional series on a common step clock.

    Step zero is the first row, including any supplied warm-up. Deliveries start
    at issue_step. Persistence repeats the last period of settled readings, using
    the most recent settled value when history is short. No history gives NaN.
    Set method='actual_future' explicitly for a perfect load/PV benchmark. It
    uses the supplied positive or signed generation in kWh and never extrapolates.

    Current tariff is observable. For future prices supply the first public
    step per delivery (NaN for unknown), on the same clock. Without a release,
    prices use persistence, including beyond the last priced interval.
    The public tariff history is independent of meter_history_start_step,
    which excludes private readings from before a site joined.
    """
    for name, value in (("issue_step", issue_step), ("steps", steps), ("meter_history_start_step", meter_history_start_step)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer")
    issue_step, steps, meter_history_start_step = map(int, (issue_step, steps, meter_history_start_step))
    if steps < 1 or not 0 <= meter_history_start_step <= issue_step:
        raise ValueError("Require steps > 0 and 0 <= meter_history_start_step <= issue_step")
    if method not in ("daily_persistence", "actual_future"):
        raise ValueError("method must be daily_persistence or actual_future")
    for value in (seconds_per_time_step, persistence_period_seconds):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Step and persistence durations must be finite and positive")

    load, pv, price = (np.asarray(v) for v in (non_shiftable_kwh, solar_kwh, price_per_kwh))
    if load.ndim != 1 or load.shape != pv.shape or load.shape != price.shape or issue_step >= len(load):
        raise ValueError("Expected aligned one-dimensional series covering issue_step")
    period = max(1, round(persistence_period_seconds / seconds_per_time_step))
    targets = issue_step + np.arange(steps)
    prior = issue_step - period + (targets - issue_step) % period
    price_prior = np.where(prior < 0, issue_step, prior)
    prior[prior < meter_history_start_step] = issue_step - 1
    if method == "actual_future":
        sources = targets
        valid = targets < len(load)
    else:
        sources = prior
        valid = prior >= meter_history_start_step

    def read(series, indices, mask):
        result = np.full(steps, np.nan)
        result[mask] = series[indices[mask]]
        result[~np.isfinite(result)] = np.nan
        return result

    # Only access a forward tariff after its own publication. A perfect
    # physical benchmark does not grant knowledge of future market prices.
    published = targets == issue_step
    if price_release_steps is not None:
        releases = np.asarray(price_release_steps)
        if releases.shape != price.shape:
            raise ValueError("price_release_steps must have one entry per delivery")
        covered = targets < len(price)
        published[covered] |= releases[targets[covered]] <= issue_step
    price_sources = np.where(published, targets, price_prior)
    prices = read(price, price_sources, np.ones(steps, dtype=bool))
    hours = seconds_per_time_step / 3600.0
    return ForecastWindow(
        steps=targets,
        non_shiftable_kw=read(load, sources, valid) / hours,
        solar_kw=np.abs(read(pv, sources, valid)) / hours,
        price_per_kwh=prices,
        published_price=published & np.isfinite(prices),
    )
