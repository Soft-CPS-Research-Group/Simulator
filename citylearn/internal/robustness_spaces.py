"""Conservative, channel-specific bounds for configured telemetry faults."""

import numpy as np
from gymnasium import spaces


def _round_outward(lower, upper, dtype):
    # Round outward, including intermediate float32 assignments in entity tables
    # and unrounded Python floats in flat outputs.
    with np.errstate(over="ignore"):
        rounded_low, rounded_high = np.asarray([lower, upper], dtype=dtype)
    # Compare in float64: NumPy 2 (NEP 50) would compare a float32 scalar with a Python float in float32.
    if float(rounded_low) > lower:
        rounded_low = np.nextafter(rounded_low, dtype.type(-np.inf))
    if float(rounded_high) < upper:
        rounded_high = np.nextafter(rounded_high, dtype.type(np.inf))
    return float(rounded_low), float(rounded_high)


def _envelope_bounds(service, event, low, high):
    if event.module == "asset" or event.mode == "missing":
        candidate_low = candidate_high = service._event_replacement_value(event)
    elif event.mode == "bias":
        candidate_low, candidate_high = low + (event.value or 0.0), high + (event.value or 0.0)
    elif event.mode == "noise" and (event.std or 0.0) > 0.0:
        candidate_low, candidate_high = -np.inf, np.inf
    elif event.mode == "clip":
        minimum = -np.inf if event.min_value is None else event.min_value
        maximum = np.inf if event.max_value is None else event.max_value
        candidate_low, candidate_high = np.clip([low, high], minimum, maximum)
    else:
        # Stuck samples an earlier value at this same point in the channel
        # pipeline, so the incoming envelope also covers its stored value.
        return low, high

    # Include inactive windows.
    return min(low, float(candidate_low)), max(high, float(candidate_high))


def _envelope(service, event, low, high, dtype):
    lower, upper = _envelope_bounds(service, event, low, high)
    if lower == low and upper == high:
        return low, high
    return _round_outward(lower, upper, dtype)


def _telemetry_events(service):
    return sorted(
        (event for event in service.events if service._module_enabled(event.module)
         and (event.module in {"observation", "forecast"}
              or (event.module == "asset" and event.target_feature in service.TELEMETRY_FEATURES))),
        key=lambda event: event.order,
    )


def _match_flat_layout_indices(service, layout, events):
    """Map each distinct event target signature to matching descriptor indices in `layout`."""
    feat_cache = {}
    asset_target_cache = {}
    key_cache = {}

    for event in events:
        key = (event.module, event.mode, event.target_type, event.target_id, event.target_feature)
        if key in key_cache:
            continue
        if event.module == "asset":
            if event.mode != "unavailable" or event.target_feature not in service.TELEMETRY_FEATURES:
                key_cache[key] = ()
            else:
                target_key = (event.target_type, event.target_id)
                matched = asset_target_cache.get(target_key)
                if matched is None:
                    matched = tuple(
                        idx for idx, descriptor in enumerate(layout)
                        if service._target_matches(event, descriptor)
                    )
                    asset_target_cache[target_key] = matched
                key_cache[key] = matched
        else:
            feat_key = (event.module, event.target_feature)
            cand = feat_cache.get(feat_key)
            if cand is None:
                cand = tuple(
                    idx for idx, descriptor in enumerate(layout)
                    if service._observation_feature_allowed(event, descriptor["target_feature"])
                )
                feat_cache[feat_key] = cand
            if not cand:
                key_cache[key] = ()
            else:
                key_cache[key] = tuple(
                    idx for idx in cand
                    if service._target_matches(event, layout[idx])
                )
    return key_cache


def adjusted_space(service, observation_space):
    events = _telemetry_events(service)
    if not events:
        return observation_space

    if isinstance(observation_space, spaces.Dict):
        specs = service.env.entity_specs["tables"]
        table_names = list(observation_space["tables"].spaces.keys())
        building_ids_tuple = tuple(str(i) for i in specs.get("building", {}).get("ids", ()))
        table_ids = {t: tuple(str(i) for i in specs[t]["ids"]) for t in table_names}
        table_features = {t: tuple(str(f) for f in specs[t]["features"]) for t in table_names}
        ev_dyn_cols = (
            tuple(idx for idx, fn in enumerate(table_features["ev"]) if fn in service._EV_DYNAMIC_TELEMETRY_FEATURES)
            if "ev" in table_features else ()
        )
        charger_ev_cols = (
            tuple(idx for idx, fn in enumerate(table_features["charger"]) if fn in service._CHARGER_EV_TELEMETRY_FEATURES)
            if "charger" in table_features else ()
        )
        child_tables = {"storage", "charger", "pv", "deferrable_appliance"}
        child_building_map = {
            t: tuple(service._building_for_entity(t, cid) for cid in table_ids[t])
            for t in table_names if t in child_tables
        }

        def _resolve_entity_coords(event):
            resolved = []
            is_asset_telemetry = event.module == "asset" and event.target_feature in service.TELEMETRY_FEATURES
            matched_b = None
            if is_asset_telemetry and event.target_type == "building":
                b_rows = service._matching_entity_rows(event, "building", building_ids_tuple)
                matched_b = {building_ids_tuple[r] for r in b_rows if 0 <= r < len(building_ids_tuple)}

            for table in table_names:
                features, ids = table_features[table], table_ids[table]
                coords = ()
                if event.target_type == table:
                    columns = (
                        range(len(features))
                        if event.module == "asset"
                        else service._matching_feature_indices(event, features)
                    )
                    rows = service._matching_entity_rows(event, table, ids)
                    if rows and columns:
                        coords = tuple((row, column) for row in rows for column in columns)
                elif is_asset_telemetry:
                    if event.target_type == "building":
                        if table in child_tables and matched_b:
                            c_rows = [idx for idx, b in enumerate(child_building_map[table]) if b in matched_b]
                            if c_rows and features:
                                coords = tuple((row, column) for row in c_rows for column in range(len(features)))
                        elif table == "ev" and matched_b and ids and ev_dyn_cols:
                            coords = tuple((row, column) for row in range(len(ids)) for column in ev_dyn_cols)
                    elif event.target_type == "charger" and table == "ev" and ids and ev_dyn_cols:
                        coords = tuple((row, column) for row in range(len(ids)) for column in ev_dyn_cols)
                    elif event.target_type == "ev" and table == "charger" and ids and charger_ev_cols:
                        coords = tuple((row, column) for row in range(len(ids)) for column in charger_ev_cols)
                if coords:
                    resolved.append((table, coords))
            return tuple(resolved)

        key_cache = {}
        table_arrays = {}
        for event in events:
            key = (event.module, event.mode, event.target_type, event.target_id, event.target_feature)
            resolved = key_cache.get(key)
            if resolved is None:
                resolved = _resolve_entity_coords(event)
                key_cache[key] = resolved
            for table, coords in resolved:
                entry = table_arrays.get(table)
                if entry is None:
                    box = observation_space["tables"].spaces[table]
                    entry = (box.low.copy(), box.high.copy(), box.dtype)
                    table_arrays[table] = entry
                low, high, dtype = entry
                for index in coords:
                    low[index], high[index] = _envelope(
                        service, event, float(low[index]), float(high[index]), dtype
                    )

        tables = {
            table: (
                spaces.Box(low=table_arrays[table][0], high=table_arrays[table][1], dtype=table_arrays[table][2])
                if table in table_arrays else box
            )
            for table, box in observation_space["tables"].spaces.items()
        }
        return spaces.Dict({**observation_space.spaces, "tables": spaces.Dict(tables)})

    result = []
    for box, layout in zip(observation_space, service._flat_observation_layout()):
        key_cache = _match_flat_layout_indices(service, layout, events)
        low = high = None
        for event in events:
            indices = key_cache[(event.module, event.mode, event.target_type, event.target_id, event.target_feature)]
            if not indices:
                continue
            if low is None:
                low, high = box.low.copy(), box.high.copy()
            for index in indices:
                low[index], high[index] = _envelope(
                    service, event, float(low[index]), float(high[index]), box.dtype
                )
        result.append(spaces.Box(low=low, high=high, dtype=box.dtype) if low is not None else box)
    return result


def adjusted_normalized_space(service, observation_space):
    """Widen normalized flat observation boxes to cover configured telemetry faults."""

    events = _telemetry_events(service)
    if not events:
        return observation_space

    env = service.env
    shared = set(getattr(env, "shared_observations", []) or [])
    periodic = set(env.buildings[0].get_periodic_observation_metadata().keys()) if env.buildings else set()
    descriptors = []

    def _normalized_entries_for_building(building, seen_shared=None):
        entries = []
        low_map, high_map = building.periodic_normalized_observation_space_limits
        for feature in building.flat_observation_order:
            is_shared = feature in shared
            if seen_shared is not None and is_shared and feature in seen_shared:
                continue
            descriptor = service._flat_feature_descriptor(
                building, feature, is_shared=is_shared, central_agent=bool(env.central_agent)
            )
            desc_idx = len(descriptors)
            descriptors.append(descriptor)
            if feature in periodic:
                entries.append((f"{feature}_cos", True, low_map, high_map, desc_idx))
                entries.append((f"{feature}_sin", True, low_map, high_map, desc_idx))
            else:
                entries.append((feature, False, low_map, high_map, desc_idx))
            if seen_shared is not None and is_shared:
                seen_shared.add(feature)
        return entries

    if env.central_agent:
        seen_shared = set()
        layouts = [[]]
        for building in env.buildings:
            layouts[0].extend(_normalized_entries_for_building(building, seen_shared=seen_shared))
    else:
        layouts = [_normalized_entries_for_building(building) for building in env.buildings]

    key_cache = _match_flat_layout_indices(service, descriptors, events)
    matching_by_desc = [[] for _ in range(len(descriptors))]
    for event in events:
        for desc_idx in key_cache[(event.module, event.mode, event.target_type, event.target_id, event.target_feature)]:
            matching_by_desc[desc_idx].append(event)

    result = []
    for box, entries in zip(observation_space, layouts):
        low, high = box.low.copy(), box.high.copy()
        changed = False
        for index, (norm_key, is_periodic, low_map, high_map, desc_idx) in enumerate(entries):
            matching = matching_by_desc[desc_idx]
            if not matching:
                continue
            x_min = float(low_map[norm_key])
            x_max = float(high_map[norm_key])
            if x_min == x_max:
                # Normalize(x_min, x_max) maps every value to 0, already within [0, 1].
                continue
            span = x_max - x_min
            if is_periodic:
                if not any(
                    event.module == "asset"
                    or event.mode in {"missing", "bias", "clip"}
                    or (event.mode == "noise" and (event.std or 0.0) > 0.0)
                    for event in matching
                ):
                    continue
                # Any finite corrupted input still maps through cos/sin into [-1, 1], which may exceed
                # discrete odd-cycle limits such as day_type before min-max normalization.
                n1 = (-1.0 - x_min) / span
                n2 = (1.0 - x_min) / span
                lower = min(float(low[index]), n1, n2)
                upper = max(float(high[index]), n1, n2)
            else:
                raw_low, raw_high = x_min, x_max
                for event in matching:
                    raw_low, raw_high = _envelope_bounds(service, event, raw_low, raw_high)
                if raw_low == x_min and raw_high == x_max:
                    continue
                n1 = (raw_low - x_min) / span
                n2 = (raw_high - x_min) / span
                lower = min(float(low[index]), n1, n2)
                upper = max(float(high[index]), n1, n2)

            if lower < float(low[index]) or upper > float(high[index]):
                low[index], high[index] = _round_outward(lower, upper, box.dtype)
                changed = True
        result.append(spaces.Box(low=low, high=high, dtype=box.dtype) if changed else box)
    return result
