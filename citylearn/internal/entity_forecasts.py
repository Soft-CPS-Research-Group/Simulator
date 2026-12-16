"""Optional, bounded series on the entity building axis."""

from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Real
from typing import Mapping

import numpy as np
from gymnasium import spaces


CONFIG_KEYS = frozenset({"enabled", "signals", "hours", "method"})
_UNITS = {"non_shiftable_kw": "kW", "solar_kw": "kW", "price_per_kwh": "currency/kWh"}


def check_forecast_access(env, *, received=False):
    # Hidden-fault evaluations can also run without an active disturbance.
    robustness = env.schema.get("robustness") or {}
    contract = robustness.get("agent_observation_contract") or {}
    if (env._robustness_service.enabled and not received) or contract.get("mode") == "hidden_faults":
        raise ValueError("Forecast windows require undisturbed inputs without hidden_faults or a received forecast")


@dataclass(frozen=True)
class EntityForecasts:
    signals: tuple[str, ...]
    hours: float
    steps: int
    method: str

    @classmethod
    def from_config(cls, config, env):
        if config is None:
            return None
        if not isinstance(config, Mapping) or set(config) - CONFIG_KEYS:
            raise ValueError(f"forecast_observations accepts only {sorted(CONFIG_KEYS)}")
        enabled = config.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("forecast_observations.enabled must be a boolean")
        if not enabled:
            return None
        if env.interface != "entity":
            raise ValueError("forecast_observations requires interface='entity'")
        check_forecast_access(env, received=config.get("method", "daily_persistence") == "daily_persistence")
        signals = config.get("signals")
        if (not isinstance(signals, (list, tuple)) or not signals
                or any(not isinstance(s, str) or s not in _UNITS for s in signals)
                or len(set(signals)) != len(signals)):
            raise ValueError(f"forecast_observations.signals must select distinct names from {list(_UNITS)}")
        hours = config.get("hours", 24)
        if isinstance(hours, bool) or not isinstance(hours, Real) or not isfinite(hours) or not 0 < hours <= 24:
            raise ValueError("forecast_observations.hours must be positive and at most 24")
        size = hours * 3600 / env.seconds_per_time_step
        if round(size) < 1 or not isclose(size, round(size), rel_tol=0, abs_tol=1e-8):
            raise ValueError("forecast_observations.hours must span whole simulation steps")
        method = config.get("method", "daily_persistence")
        if method not in ("daily_persistence", "actual_future"):
            raise ValueError("forecast_observations.method must be daily_persistence or actual_future")
        return cls(tuple(signals), float(hours), round(size), method)

    def metadata(self):
        return {
            "version": "entity_forecasts_v1",
            "signals": list(self.signals),
            "first_delivery": "current_step",
            "steps": self.steps,
            "hours": self.hours,
            "method": self.method,
        }

    def specs(self, ids):
        return {
            **self.metadata(),
            "ids": list(ids),
            "units": {name: _UNITS[name] for name in self.signals},
            "axes": ["building", "delivery"],
            "missing": "zero_with_valid_mask",
            "published_price": "price_per_kwh" in self.signals,
        }

    def space(self, rows):
        shape = (rows, self.steps)
        fields = {name: spaces.Box(-np.inf, np.inf, shape, dtype=np.float32) for name in self.signals}
        fields["valid"] = spaces.Dict({name: spaces.Box(0, 1, shape, dtype=np.int8) for name in self.signals})
        if "price_per_kwh" in self.signals:
            fields["published_price"] = spaces.Box(0, 1, shape, dtype=np.int8)
        return spaces.Dict(fields)

    def observe(self, env, ids, *, received=None, price_clock=None):
        # Keep each snapshot independent, including across layout changes and resets.
        shape = (len(ids), self.steps)
        data = {name: np.zeros(shape, dtype=np.float32) for name in self.signals}
        valid = {name: np.empty(shape, dtype=np.int8) for name in self.signals}
        if "price_per_kwh" in self.signals:
            data["published_price"] = np.empty(shape, dtype=np.int8)
        for row, name in enumerate(ids):
            if received is None:
                window = env.forecast_window(name, self.steps, method=self.method)
            else:
                window = received.for_site(env, name, self.steps, price_clock)
            for signal in self.signals:
                values = getattr(window, signal)
                available = np.isfinite(values)
                valid[signal][row] = available
                np.copyto(data[signal][row], values, where=available)
            if "published_price" in data:
                data["published_price"][row] = window.published_price
        return {**data, "valid": valid}
