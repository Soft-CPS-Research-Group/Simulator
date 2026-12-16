"""Receive causal entity forecasts after the site's observation faults.

Keep only changed meter samples from the last day. A failed actuator does
not interrupt this channel. A failed link masks delivery to its own site.
"""
from collections import defaultdict, deque
import re

import numpy as np


_POINT = re.compile(r"forecast_(price|pv|load)_next_(\d+)(m|h)(?:_kw)?$")
_PRICE = re.compile(r"electricity_pricing_predicted_([123])$")
_CHANNEL = {"price": "price_per_kwh", "pv": "solar_kw", "load": "non_shiftable_kw"}
_METERS = {
    "non_shiftable_load": "non_shiftable_kw", "load_power_kw": "non_shiftable_kw",
    "solar_generation": "solar_kw", "pv_power_kw": "solar_kw", "generation_power_kw": "solar_kw",
}


def _locations(event, seconds, horizons, count):
    feature = event.target_feature
    if feature == "*":
        channels = ("price",) if event.target_type == "district" else _CHANNEL
        for channel in channels:
            for index in range(count):
                yield _CHANNEL[channel], index
    elif (match := _PRICE.fullmatch(feature)):
        yield "price_per_kwh", horizons[int(match[1]) - 1]
    elif (match := _POINT.fullmatch(feature)):
        lead = int(match[2]) * (60 if match[3] == "m" else 3600)
        if lead % seconds == 0:
            yield _CHANNEL[match[1]], int(lead // seconds)


class ForecastDelivery:
    def __init__(self, env):
        self.period = max(1, round(86400 / env.seconds_per_time_step))
        self.changes = defaultdict(deque)
        self.stuck = {}

    def deliver(self, env, request, payload):
        service = env._robustness_service
        step = service._global_time_step()
        tables = env.entity_specs["tables"]
        names = tables["building"]["ids"]
        active = service._active_observation_events(step)
        events = defaultdict(list)
        district = tables["district"]["ids"]
        for event in active:
            if event.target_type == "district":
                if service._matching_entity_rows(event, "district", district):
                    for name in names:
                        events[name].append(event)
            elif event.target_type == "building":
                for i in service._matching_entity_rows(event, "building", names):
                    events[names[i]].append(event)
            elif event.target_type == "pv" and event.module == "observation":
                ids = tables["pv"]["ids"]
                for i in service._matching_entity_rows(event, "pv", ids):
                    name = service._building_for_entity("pv", ids[i])
                    events[name].append(event)
        # Repeated observation reads at the same clock must be idempotent.
        self._remember(env, payload, tables, events)
        price_clock = env._forecast_price_release_steps
        if price_clock is not None:
            start = step - env.time_step
            size = len(env.buildings[0].pricing.electricity_pricing)
            price_clock = price_clock[start:start + size] - start
        data = request.observe(env, names, received=self, price_clock=price_clock)
        horizons = payload["meta"]["forecast_config"]["price_horizon_steps"]
        for row, name in enumerate(names):
            self._apply(env, data, name, row, events[name], step, horizons, request.steps)
        payload["forecasts"] = data
        payload["meta"]["forecast_observations"]["disturbances_applied"] = True

    def _remember(self, env, payload, tables, events):
        # The observation at t reports the settled measurement for t - 1.
        t = env.time_step
        if not t:
            return
        for name, changes in list(self.changes.items()):
            while changes and changes[0][0] < t - self.period:
                changes.popleft()
            if not changes:
                del self.changes[name]
        for name, faults in events.items():
            samples = {}
            for fault in faults:
                if fault.target_type == "district" or fault.module != "observation":
                    continue
                feature = fault.target_feature
                if feature == "*":
                    fields = ("non_shiftable_load", "solar_generation") if fault.target_type == "building" else ("generation_power_kw",)
                else:
                    fields = (feature,)
                for field in fields:
                    if field not in _METERS:
                        continue
                    signal = _METERS[field]
                    if fault.mode == "missing":
                        samples[signal] = np.nan
                        continue
                    # Aliases share a sensor. Prefer its actual energy reading.
                    if signal in samples and (np.isnan(samples[signal]) or field.endswith("_kw")):
                        continue
                    spec = tables[fault.target_type]
                    if field not in spec["features"]:
                        continue
                    row = next((i for i, key in enumerate(spec["ids"])
                                if env._robustness_service._building_for_entity(fault.target_type, key) == name), None)
                    if row is None:
                        continue
                    value = payload["tables"][fault.target_type][row, spec["features"].index(field)]
                    if not field.endswith("_kw"):
                        value *= 3600 / env.seconds_per_time_step
                    samples[signal] = max(float(value), 0.0)
            if samples:
                changes = self.changes[name]
                if changes and changes[-1][0] == t - 1:
                    changes.pop()
                changes.append((t - 1, samples))

    def for_site(self, env, name, count, price_clock):
        window = env._forecast_window(name, count, price_release_steps=price_clock)
        changes = self.changes.get(name)
        if not changes:
            return window
        first = 0 if env.topology_mode != "dynamic" else env._topology_service.current_membership_start(name)
        prior = window.steps - self.period
        prior[prior < first] = env.time_step - 1
        for source, samples in changes:
            if source >= first:
                for signal, value in samples.items():
                    getattr(window, signal)[prior == source] = value
        return window

    def _apply(self, env, data, name, row, events, step, horizons, count):
        service = env._robustness_service
        seen = set()
        for event in events:
            if (event.module == "observation" and event.mode == "missing" and
                    event.target_type == "building" and event.target_feature == "*" and
                    (event.category == "site_offline" or event.event_domain == "COMMUNICATION_LINK")):
                for signal, mask in data["valid"].items():
                    mask[row] = 0
                    data[signal][row] = 0
                break
            if event.module != "forecast":
                continue
            for signal, index in _locations(event, env.seconds_per_time_step, horizons, count):
                if index >= count or signal not in data["valid"] or not data["valid"][signal][row, index]:
                    continue
                # A single cause can be declared through building and district
                # aliases. Apply its operation just once to this delivery.
                key = (event.cause_id or event.event_id, event.mode, event.value, event.std,
                       event.min_value, event.max_value, signal, index)
                if key in seen:
                    continue
                seen.add(key)
                if event.mode == "missing":
                    data[signal][row, index] = 0
                    data["valid"][signal][row, index] = 0
                else:
                    target = f"{name}:{signal}:{index}"
                    value = service._apply_observation_value(
                        event, data[signal][row, index], target, step, stuck_values=self.stuck,
                    )
                    data[signal][row, index] = value if signal == "price_per_kwh" else max(0.0, value)
        if "published_price" in data:
            data["published_price"][row] &= data["valid"]["price_per_kwh"][row]
