"""Regression tests for SoftCPS 3.0.2: incoming EV catalogue stability, windowed target validation, and fast bounds."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from gymnasium import spaces
import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.internal.robustness_spaces import (
    _envelope,
    _telemetry_events,
    adjusted_normalized_space,
    adjusted_space,
)
from citylearn.wrappers import NormalizedObservationWrapper
from private_access import robustness_service
from test_robustness import _clean_schema, _copy_schema, _event, _write_events


def _zero_entity_actions(env: CityLearnEnv):
    return {
        table: np.zeros(box.shape, dtype=box.dtype)
        for table, box in env.action_space["tables"].spaces.items()
    }


def _naive_reference_adjusted_space(service, observation_space):
    """Unindexed reference implementation of adjusted_space for bit-for-bit parity checks."""
    events = _telemetry_events(service)
    if not events:
        return observation_space

    def adjust_box(box, applications):
        low, high = box.low.copy(), box.high.copy()
        for event, index in applications:
            low[index], high[index] = _envelope(
                service, event, float(low[index]), float(high[index]), box.dtype
            )
        return spaces.Box(low=low, high=high, dtype=box.dtype)

    if isinstance(observation_space, spaces.Dict):
        specs = service.env.entity_specs["tables"]
        tables = {}
        building_ids_list = list(specs.get("building", {}).get("ids", []))
        for table, box in observation_space["tables"].spaces.items():
            applications = []
            features, ids = specs[table]["features"], specs[table]["ids"]
            for event in events:
                if event.target_type == table:
                    columns = (
                        range(len(features))
                        if event.module == "asset"
                        else service._matching_feature_indices(event, features)
                    )
                    for row in service._matching_entity_rows(event, table, ids):
                        applications.extend((event, (row, column)) for column in columns)
                    continue
                if event.module != "asset" or event.target_feature not in service.TELEMETRY_FEATURES:
                    continue
                if event.target_type == "building":
                    b_rows = service._matching_entity_rows(event, "building", building_ids_list)
                    matched_b = {str(building_ids_list[r]) for r in b_rows if 0 <= r < len(building_ids_list)}
                    if table in {"storage", "charger", "pv", "deferrable_appliance"} and matched_b:
                        c_rows = [
                            idx for idx, cid in enumerate(ids)
                            if service._building_for_entity(table, cid) in matched_b
                        ]
                        for row in c_rows:
                            applications.extend((event, (row, column)) for column in range(len(features)))
                    elif table == "ev" and matched_b:
                        ev_cols = [
                            idx for idx, fn in enumerate(features)
                            if fn in service._EV_DYNAMIC_TELEMETRY_FEATURES
                        ]
                        for row in range(len(ids)):
                            applications.extend((event, (row, column)) for column in ev_cols)
                elif event.target_type == "charger" and table == "ev":
                    ev_cols = [
                        idx for idx, fn in enumerate(features)
                        if fn in service._EV_DYNAMIC_TELEMETRY_FEATURES
                    ]
                    for row in range(len(ids)):
                        applications.extend((event, (row, column)) for column in ev_cols)
                elif event.target_type == "ev" and table == "charger":
                    c_cols = [
                        idx for idx, fn in enumerate(features)
                        if fn in service._CHARGER_EV_TELEMETRY_FEATURES
                    ]
                    for row in range(len(ids)):
                        applications.extend((event, (row, column)) for column in c_cols)
            tables[table] = adjust_box(box, applications) if applications else box
        return spaces.Dict({**observation_space.spaces, "tables": spaces.Dict(tables)})

    result = []
    for box, layout in zip(observation_space, service._flat_observation_layout()):
        applications = [
            (event, index)
            for event in events
            for index, descriptor in enumerate(layout)
            if service._observation_event_matches(event, descriptor)
        ]
        result.append(adjust_box(box, applications) if applications else box)
    return result


def test_cropped_window_preserves_declared_incoming_ev_channels_and_masks(tmp_path: Path):
    schema = _copy_schema(tmp_path, name="cropped_incoming_catalogue", interface="entity", enabled=False)
    schema["observations"]["electric_vehicle_charger_incoming_state"] = {
        "active": True,
        "shared_in_central_agent": False,
    }
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True,
        "shared_in_central_agent": False,
    }
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_arrival_time"] = {
        "active": True,
        "shared_in_central_agent": False,
    }
    # Ensure step 6 has incoming state == 2 while cropped window 0..3 has none.
    dataset_dir = Path(schema["_dataset_dir"])
    charger_csv = dataset_dir / "charger_1_1.csv"
    df = pd.read_csv(charger_csv)
    df.loc[0:3, "electric_vehicle_charger_state"] = 0
    df.loc[6, "electric_vehicle_charger_state"] = 2
    df.to_csv(charger_csv, index=False)

    env_full = CityLearnEnv(
        _clean_schema(schema),
        interface="entity",
        central_agent=False,
        simulation_start_time_step=0,
        simulation_end_time_step=7,
        episode_time_steps=[(0, 3)],
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    env_crop = CityLearnEnv(
        _clean_schema(schema),
        interface="entity",
        central_agent=False,
        simulation_start_time_step=0,
        simulation_end_time_step=3,
        episode_time_steps=[(0, 3)],
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        full_features = env_full.entity_specs["tables"]["charger"]["features"]
        crop_features = env_crop.entity_specs["tables"]["charger"]["features"]
        expected_incoming = {
            "incoming_state",
            "incoming_ev_estimated_soc_arrival",
            "incoming_ev_estimated_arrival_time_step",
            "incoming_ev_required_soc_departure",
            "incoming_ev_departure_time_step",
            "incoming_ev_hours_until_departure",
            "incoming_ev_time_until_departure_ratio",
        }
        assert expected_incoming.issubset(set(crop_features))
        assert full_features == crop_features
        assert "charger_to_ev_incoming" in env_crop.entity_specs["edges"]

        obs_f, _ = env_full.reset(seed=0)
        obs_c, _ = env_crop.reset(seed=0)
        inc_cols = [crop_features.index(name) for name in sorted(expected_incoming)]
        state_col = crop_features.index("incoming_state")
        sentinel_cols = [crop_features.index(name) for name in sorted(expected_incoming - {"incoming_state"})]

        for _ in range(3):
            assert np.array_equal(obs_f["tables"]["charger"][:, inc_cols], obs_c["tables"]["charger"][:, inc_cols])
            assert np.all(obs_c["tables"]["charger"][:, state_col] == 0.0)
            assert np.all(obs_c["tables"]["charger"][:, sentinel_cols] == -1.0)
            assert np.all(obs_c["edges"]["charger_to_ev_incoming"] == -1)
            assert np.all(obs_c["edges"]["charger_to_ev_incoming_mask"] == 0.0)
            obs_f, *_ = env_full.step(_zero_entity_actions(env_full))
            obs_c, *_ = env_crop.step(_zero_entity_actions(env_crop))
    finally:
        env_full.close()
        env_crop.close()


def test_windowed_vs_full_robustness_validation_and_absolute_calendar(tmp_path: Path):
    schema = _copy_schema(tmp_path, name="windowed_validation", interface="entity")
    schema["episode_time_steps"] = None
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True,
        "shared_in_central_agent": False,
    }
    _write_events(
        schema,
        [
            # Before cropped window [3, 5]: targets an out-of-window removed/unknown entity in cropped mode,
            # which must be rejected on full-history load [0, 7] yet ignored when loading only [3, 5].
            _event(
                event_id="before_window_unloaded_entity",
                module="observation",
                target_type="building",
                target_id="Unloaded_Before_Window",
                target_feature="non_shiftable_load",
                start=0,
                end=1,
                mode="bias",
                value=1.5,
            ),
            # Active inside cropped window [3, 5] at absolute step 4.
            _event(
                event_id="inside_window_bias",
                module="observation",
                target_type="building",
                target_id="Building_1",
                target_feature="non_shiftable_load",
                start=4,
                end=4,
                mode="missing",
                replacement_value=-777.0,
            ),
            # After cropped window [3, 5]: preserved in calendar without blocking [3, 5].
            _event(
                event_id="after_window_unloaded_entity",
                module="observation",
                target_type="building",
                target_id="Unloaded_After_Window",
                target_feature="non_shiftable_load",
                start=6,
                end=7,
                mode="bias",
                value=-0.5,
            ),
        ],
    )

    # 1. Full dataset history load [0, 7] (even with a short episode) MUST validate all events and reject.
    with pytest.raises(ValueError, match="before_window_unloaded_entity"):
        CityLearnEnv(
            _clean_schema(schema),
            interface="entity",
            central_agent=False,
            episode_time_steps=[(3, 5)],
            random_seed=0,
            render_mode="none",
            export_kpis_on_episode_end=False,
        )

    # 2. Cropped simulation window [3, 5] opens cleanly, preserves all 3 events & absolute steps, and applies step 4.
    env_crop = CityLearnEnv(
        _clean_schema(schema),
        interface="entity",
        central_agent=False,
        simulation_start_time_step=3,
        simulation_end_time_step=5,
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        service = robustness_service(env_crop)
        assert [(e.event_id, e.start_time_step, e.end_time_step) for e in service.events] == [
            ("before_window_unloaded_entity", 0, 1),
            ("inside_window_bias", 4, 4),
            ("after_window_unloaded_entity", 6, 7),
        ]
        obs, _ = env_crop.reset(seed=0)
        b_feats = env_crop.entity_specs["tables"]["building"]["features"]
        load_col = b_feats.index("non_shiftable_load")
        assert obs["tables"]["building"][0, load_col] != pytest.approx(-777.0)

        # Step from 3 -> 4: absolute step 4 must trigger inside_window_bias.
        obs_4, *_ = env_crop.step(_zero_entity_actions(env_crop))
        assert obs_4["tables"]["building"][0, load_col] == pytest.approx(-777.0)

        # Step from 4 -> 5: absolute step 5 is clean again, and BAU evaluation succeeds.
        obs_5, *_ = env_crop.step(_zero_entity_actions(env_crop))
        assert obs_5["tables"]["building"][0, load_col] != pytest.approx(-777.0)
        assert set(service.history.keys()) == {4}
        kpis = env_crop.evaluate_v2(include_business_as_usual=True)
        assert not kpis.empty
    finally:
        env_crop.close()

    # 3. Invalid target on an event touching the cropped window [3, 5] MUST still be rejected.
    bad_window_schema = deepcopy(schema)
    _write_events(
        bad_window_schema,
        [
            _event(
                event_id="invalid_inside_window",
                module="observation",
                target_type="building",
                target_id="Unknown_In_Window",
                target_feature="non_shiftable_load",
                start=2,
                end=3,
                mode="bias",
                value=1.0,
            )
        ],
    )
    with pytest.raises(ValueError, match="invalid_inside_window"):
        CityLearnEnv(
            _clean_schema(bad_window_schema),
            interface="entity",
            central_agent=False,
            simulation_start_time_step=3,
            simulation_end_time_step=5,
            random_seed=0,
            render_mode="none",
            export_kpis_on_episode_end=False,
        )


@pytest.mark.parametrize("interface,central", [("entity", True), ("flat", True), ("flat", False)])
def test_indexed_adjusted_space_matches_reference_bit_for_bit(tmp_path: Path, interface: str, central: bool):
    schema = _copy_schema(tmp_path, name=f"bounds_parity_{interface}_{central}", interface=interface)
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True,
        "shared_in_central_agent": False,
    }
    rows = []
    for idx in range(40):
        rows.append(
            _event(
                event_id=f"load_bias_{idx}",
                module="observation",
                target_type="building",
                target_id="Building_1",
                target_feature="non_shiftable_load",
                start=idx % 6,
                end=(idx % 6) + 1,
                mode="bias",
                value=0.125 if idx % 2 == 0 else -0.075,
            )
        )
    rows.extend(
        [
            _event(
                event_id="load_clip",
                module="observation",
                target_type="building",
                target_id="*",
                target_feature="non_shiftable_load",
                start=1,
                end=3,
                mode="clip",
                min_value=-0.5,
                max_value=4.5,
            ),
            _event(
                event_id="pricing_forecast_noise",
                module="forecast",
                target_type="district",
                target_id="*",
                target_feature="electricity_pricing_predicted_1",
                start=0,
                end=4,
                mode="noise",
                std=0.05,
            ),
            _event(
                event_id="building_telemetry_unavail",
                module="asset",
                target_type="building",
                target_id="Building_1",
                target_feature="telemetry",
                start=2,
                end=2,
                mode="unavailable",
                replacement_value=-555.0,
            ),
        ]
    )
    _write_events(schema, rows)

    env = CityLearnEnv(
        _clean_schema(schema),
        interface=interface,
        central_agent=central,
        episode_time_steps=4,
        random_seed=22,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        service = robustness_service(env)
        if interface == "entity":
            nominal = env._entity_service.observation_space
            fast = adjusted_space(service, nominal)
            slow = _naive_reference_adjusted_space(service, nominal)
            for table in fast["tables"].spaces:
                assert np.array_equal(
                    fast["tables"][table].low, slow["tables"][table].low, equal_nan=True
                )
                assert np.array_equal(
                    fast["tables"][table].high, slow["tables"][table].high, equal_nan=True
                )

        nominal_flat = env._get_flat_observation_space()
        fast_flat = adjusted_space(service, nominal_flat)
        slow_flat = _naive_reference_adjusted_space(service, nominal_flat)
        for f_box, s_box in zip(fast_flat, slow_flat):
            assert np.array_equal(f_box.low, s_box.low, equal_nan=True)
            assert np.array_equal(f_box.high, s_box.high, equal_nan=True)

        if interface == "flat":
            wrapped = NormalizedObservationWrapper(env)
            norm_space = adjusted_normalized_space(service, wrapped._nominal_observation_space())
            assert len(norm_space) == len(fast_flat)
    finally:
        env.close()
