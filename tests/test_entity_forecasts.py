"""Opt-in policy windows, separate from scalar tables and from realized history."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from citylearn import CityLearnEnv

ROOT = Path(__file__).parent / "data/minute_ev_demo"
ALL = ["non_shiftable_kw", "solar_kw", "price_per_kwh"]


def make(config=None, *, interface="entity", schema=None, **kwargs):
    return CityLearnEnv(
        str(ROOT / "schema.json") if schema is None else schema,
        interface=interface, offline=True, central_agent=False, render_mode="none",
        forecast_observations=config, **kwargs,
    )


def advance(env):
    return env.step({"tables": {name: np.zeros(space.shape, dtype=np.float32)
                                for name, space in env.action_space["tables"].items()}})


def test_default_is_opt_in_and_does_not_change_physics_or_tables():
    with closing(make()) as original, closing(make({"signals": ALL})) as extended:
        left, _ = original.reset(seed=42)
        right, _ = extended.reset(seed=42)
        assert "forecasts" not in original.observation_space.spaces
        assert "forecasts" not in original.entity_specs
        assert not right["forecasts"]["valid"]["solar_kw"].any()
        assert right["forecasts"]["published_price"].sum() == 1
        spec = extended.entity_specs["forecasts"]
        assert spec["hours"] == 24 and spec["steps"] == 96
        assert spec["ids"] == extended.entity_specs["tables"]["building"]["ids"]
        assert {k: v for k, v in extended.entity_specs.items() if k != "forecasts"} == original.entity_specs
        for t in range(8):
            assert extended.observation_space.contains(right)
            assert "forecasts" not in left
            assert right["meta"]["forecast_observations"]["method"] == "daily_persistence"
            assert {k: v for k, v in right["meta"].items() if k != "forecast_observations"} == left["meta"]
            for group in ("tables", "edges"):
                for key in left[group]:
                    np.testing.assert_array_equal(left[group][key], right[group][key])
            data = right["forecasts"]
            for name in ALL:
                assert data[name].shape == (1, 96)
                assert np.isfinite(data[name]).all()
            if t == 1:
                np.testing.assert_allclose(data["non_shiftable_kw"], 4.8)
                data["non_shiftable_kw"].fill(-999)
                np.testing.assert_allclose(extended.observations["forecasts"]["non_shiftable_kw"], 4.8)
            if t < 7:
                left, lr, lt, lc, _ = advance(original)
                right, rr, rt, rc, _ = advance(extended)
                np.testing.assert_array_equal(lr, rr)
                assert (lt, lc) == (rt, rc)
        assert rt or rc
        again, _ = extended.reset(seed=42)
        assert not again["forecasts"]["valid"]["non_shiftable_kw"].any()


def test_explicit_perfect_window_rolls_and_pads_missing_deliveries_in_a_crop():
    config = {"signals": ["non_shiftable_kw"], "hours": 1, "method": "actual_future"}
    with closing(make(config, simulation_start_time_step=1, simulation_end_time_step=5,
                      episode_time_steps=5)) as env:
        obs, _ = env.reset()
        data = obs["forecasts"]
        assert obs["meta"]["forecast_observations"]["method"] == "actual_future"
        assert set(data) == {"non_shiftable_kw", "valid"}
        assert set(data["valid"]) == {"non_shiftable_kw"}
        np.testing.assert_allclose(data["non_shiftable_kw"], [[4.4, 4.0, 3.6, 3.2]])
        advance(env)
        obs = advance(env)[0]
        np.testing.assert_array_equal(obs["forecasts"]["valid"]["non_shiftable_kw"], [[1, 1, 1, 0]])
        np.testing.assert_allclose(obs["forecasts"]["non_shiftable_kw"], [[3.6, 3.2, 3.6, 0]])
        assert env.observation_space.contains(obs)


def test_schema_setting_and_dynamic_membership_rebuild_and_reset():
    schema = json.loads((ROOT / "schema.json").read_text())
    schema.update(root_directory=str(ROOT), topology_mode="dynamic",
                  forecast_observations={"signals": ["non_shiftable_kw"], "hours": 0.5})
    schema["buildings"]["B"] = {**schema["buildings"]["Building_1"], "chargers": {}}
    schema["topology_events"] = [
        {"id": "out", "time_step": 2, "operation": "remove_member", "target_member_id": "B"},
        {"id": "back", "time_step": 4, "operation": "add_member", "target_member_id": "B"},
    ]
    with closing(make(schema=schema)) as env:
        obs, _ = env.reset()
        for t, n in enumerate((2, 2, 1, 1, 2, 2)):
            assert env.observation_space.contains(obs)
            assert env.entity_specs["forecasts"]["ids"] == env.entity_specs["tables"]["building"]["ids"]
            valid = obs["forecasts"]["valid"]["non_shiftable_kw"]
            assert valid.shape == (n, 2)
            if t == 4:
                assert valid[0].all() and not valid[1].any()
            if t == 5:
                assert valid.all()
            obs = advance(env)[0]
        assert not env.reset()[0]["forecasts"]["valid"]["non_shiftable_kw"].any()


@pytest.mark.parametrize("change", [
    {"hours": x} for x in (0, -1, 25, 0.3, True, float("inf"), float("nan"), "24")
] + [{"signals": []}, {"signals": "solar_kw"}, {"signals": ["solar_kw", "solar_kw"]},
     {"signals": ["unknown"]}, {"method": "unknown"}, {"unbounded": True}])
def test_bad_request_fails_before_interaction(change):
    with pytest.raises(ValueError, match="forecast_observations"):
        make({"signals": ALL, **change})


def test_flat_and_perfect_robust_windows_are_rejected():
    with pytest.raises(ValueError, match="interface='entity'"):
        make({"signals": ALL}, interface="flat")
    root = Path(__file__).parents[1] / "data/datasets/citylearn_challenge_2022_phase_all_robustness"
    with pytest.raises(ValueError, match="undisturbed"):
        make({"signals": ALL, "method": "actual_future"}, schema=str(root / "schema.json"), episode_time_steps=5)
    with closing(make({"signals": ALL}, schema=str(root / "schema.json"), episode_time_steps=5)) as env:
        obs, _ = env.reset()
        assert obs["meta"]["forecast_observations"]["disturbances_applied"]
        with pytest.raises(ValueError, match="undisturbed"):
            env.forecast_window(env.buildings[0].name, 4)



def test_pairing_records_effective_forecasts_separately_from_physics():
    from citylearn.internal.comparison import context

    schema = json.loads((ROOT / "schema.json").read_text())
    schema.update(root_directory=str(ROOT), forecast_observations={"signals": ["solar_kw"]})
    with closing(make()) as original, closing(make(schema=schema)) as causal, closing(
        make({"signals": ["solar_kw"], "method": "actual_future"}, schema=schema)
    ) as perfect:
        snapshots = [context(env, {}) for env in (original, causal, perfect)]
        assert len({s["physical_configuration_sha256"] for s in snapshots}) == 1
        assert "forecast_observations" not in snapshots[0]["observation"]
        assert snapshots[1]["observation"]["forecast_observations"]["method"] == "daily_persistence"
        assert snapshots[2]["observation"]["forecast_observations"]["method"] == "actual_future"


def test_hidden_observations_cannot_be_recovered_from_windows_even_without_events():
    schema = json.loads((ROOT / "schema.json").read_text())
    contract = {"mode": "hidden_faults", "features": {"building": ["electrical_storage_soc"]}}
    schema.update(root_directory=str(ROOT), robustness={"enabled": False, "agent_observation_contract": contract})
    with pytest.raises(ValueError, match="hidden_faults"):
        make({"signals": ["solar_kw"]}, schema=schema)
    with closing(make(schema=schema)) as env:
        with pytest.raises(ValueError, match="hidden_faults"):
            env.forecast_window("Building_1", 1)


def test_constructor_can_turn_off_a_schema_window():
    schema = json.loads((ROOT / "schema.json").read_text())
    schema.update(root_directory=str(ROOT), forecast_observations={"signals": ["solar_kw"]})
    with closing(make({"enabled": False}, schema=schema)) as env:
        assert "forecasts" not in env.reset()[0]
        assert "forecasts" not in env.entity_specs
    with pytest.raises(ValueError, match="enabled"):
        make({"enabled": "false"}, schema=schema)


def disturbed(tmp_path, faults, *, modules=None):
    import pandas as pd

    path = tmp_path / "events.csv"
    pd.DataFrame([
        {"event_id": f"event_{i}", "module": "observation", "target_type": "building",
         "target_id": "Building_1", "target_feature": "non_shiftable_load", "mode": "missing",
         "start_time_step": 1, "end_time_step": 1, **fault}
        for i, fault in enumerate(faults)
    ]).to_csv(path, index=False)
    schema = json.loads((ROOT / "schema.json").read_text())
    schema.update(root_directory=str(ROOT), robustness={
        "enabled": True, "events_file": str(path), "modules": modules or {},
    })
    schema["buildings"]["B"] = {**schema["buildings"]["Building_1"], "chargers": {}}
    return schema


def test_meter_gaps_follow_only_the_sample_used_by_persistence(tmp_path):
    schema = disturbed(tmp_path, [{}])
    with closing(make({"signals": ALL}, schema=schema)) as env:
        env.reset()
        obs = advance(env)[0]
        f = obs["forecasts"]
        assert not f["valid"]["non_shiftable_kw"][0].any()
        assert f["valid"]["non_shiftable_kw"][1].all()
        assert f["valid"]["price_per_kwh"].all() and f["valid"]["solar_kw"].all()
        assert not f["non_shiftable_kw"][0].any()
        assert env.observation_space.contains(obs)
        f = advance(env)[0]["forecasts"]
        assert np.flatnonzero(~f["valid"]["non_shiftable_kw"][0].astype(bool)).tolist() == [94]
        assert f["valid"]["non_shiftable_kw"][1].all()
        env.reset()
        assert not env.observations["forecasts"]["valid"]["non_shiftable_kw"].any()


def test_received_load_uses_perturbed_meter_and_does_not_change_physics(tmp_path):
    schema = disturbed(tmp_path, [{"mode": "bias", "value": 0.25}])
    with closing(make({"signals": ALL}, schema=schema)) as env, closing(make(schema=schema)) as baseline:
        env.reset()
        baseline.reset()
        first = advance(env)[0]
        other = advance(baseline)[0]
        np.testing.assert_allclose(first["forecasts"]["non_shiftable_kw"][:, 0], [5.8, 4.8])
        for table in other["tables"]:
            np.testing.assert_array_equal(first["tables"][table], other["tables"][table])
        again = env.observations
        np.testing.assert_array_equal(again["forecasts"]["non_shiftable_kw"], first["forecasts"]["non_shiftable_kw"])
        np.testing.assert_array_equal(again["forecasts"]["published_price"], first["forecasts"]["published_price"])
        np.testing.assert_allclose(advance(env)[0]["forecasts"]["non_shiftable_kw"][0, 94], 5.8)


@pytest.mark.parametrize("reason", [{"event_domain": "COMMUNICATION_LINK"}, {"category": "site_offline"}])
def test_site_link_failure_masks_one_receiver_then_recovers(tmp_path, reason):
    schema = disturbed(tmp_path, [{"target_feature": "*", **reason}])
    with closing(make({"signals": ALL}, schema=schema)) as env:
        env.reset()
        f = advance(env)[0]["forecasts"]
        for signal in ALL:
            assert not f["valid"][signal][0].any() and not f[signal][0].any()
            assert f["valid"][signal][1].all()
        assert not f["published_price"][0].any()
        assert advance(env)[0]["forecasts"]["valid"]["price_per_kwh"].all()


@pytest.mark.parametrize("mode", ["bias", "missing", "stuck", "noise", "clip"])
def test_forecast_event_only_touches_target_delivery(tmp_path, mode):
    event = {"target_type": "district", "target_id": "*", "module": "forecast",
             "target_feature": "electricity_pricing_predicted_2", "mode": mode,
             "value": 0.3, "std": 0.5, "min_value": 1.5, "cause_id": "common"}
    schema = disturbed(tmp_path, [event, event])
    with closing(make({"signals": ALL}, schema=schema)) as env:
        env.set_forecast_price_release_steps(np.zeros(8))
        env.reset(seed=11)
        f = advance(env)[0]["forecasts"]
        assert f["valid"]["solar_kw"].all() and f["valid"]["non_shiftable_kw"].all()
        assert f["valid"]["price_per_kwh"][:, :2].all()
        assert f["valid"]["price_per_kwh"][:, 3:].all()
        expected = env.buildings[0].pricing.electricity_pricing
        np.testing.assert_allclose(f["price_per_kwh"][0, [0, 1, 3]], expected[[1, 2, 4]])
        if mode == "missing":
            assert not f["valid"]["price_per_kwh"][:, 2].any()
            assert not f["published_price"][:, 2].any()
            assert not f["price_per_kwh"][:, 2].any()
        elif mode == "bias":
            np.testing.assert_allclose(f["price_per_kwh"][:, 2], expected[3] + 0.3)
        elif mode == "clip":
            np.testing.assert_allclose(f["price_per_kwh"][:, 2], max(expected[3], 1.5))
        elif mode == "noise":
            assert f["price_per_kwh"][0, 2] != expected[3]
        np.testing.assert_array_equal(f["price_per_kwh"], env.observations["forecasts"]["price_per_kwh"])
        assert advance(env)[0]["forecasts"]["valid"]["price_per_kwh"].all()


@pytest.mark.parametrize("module,feature,mode", [
    ("action", "electrical_storage", "dropout"),
    ("asset", "both", "unavailable"),
])
def test_storage_fault_keeps_the_forecast_link_open(tmp_path, module, feature, mode):
    schema = disturbed(tmp_path, [{
        "module": module, "target_type": "storage", "target_feature": feature, "mode": mode,
    }])
    plain = {**schema, "robustness": {"enabled": False}}
    with closing(make({"signals": ALL}, schema=schema)) as env, closing(make({"signals": ALL}, schema=plain)) as ref:
        env.reset()
        ref.reset()
        actual = advance(env)[0]["forecasts"]
        expected = advance(ref)[0]["forecasts"]
        for signal in ALL:
            np.testing.assert_array_equal(actual[signal], expected[signal])
            np.testing.assert_array_equal(actual["valid"][signal], expected["valid"][signal])


def test_disabled_fault_module_does_not_corrupt_a_window(tmp_path):
    schema = disturbed(tmp_path, [{}], modules={"observations": False})
    with closing(make({"signals": ["non_shiftable_kw"]}, schema=schema)) as env:
        env.reset()
        np.testing.assert_allclose(advance(env)[0]["forecasts"]["non_shiftable_kw"], 4.8)


def test_unrelated_sensor_preserves_nominal_windows_and_tariff_clock(tmp_path):
    schema = disturbed(tmp_path, [{"target_feature": "solar_generation"}])
    plain = {**schema, "robustness": {"enabled": False}}
    with closing(make({"signals": ALL}, schema=schema)) as env, closing(make({"signals": ALL}, schema=plain)) as ref:
        env.reset()
        ref.reset()
        f = advance(env)[0]["forecasts"]
        baseline = advance(ref)[0]["forecasts"]
        for signal in ("price_per_kwh", "non_shiftable_kw"):
            np.testing.assert_array_equal(f[signal], baseline[signal])
        assert not f["valid"]["solar_kw"][0].any()
        assert f["valid"]["solar_kw"][1].all()
        env.set_forecast_price_release_steps(np.array([0, 0, 1, 2, 4, 5, 6, 7]))
        assert env.observations["forecasts"]["published_price"][0, :4].tolist() == [1, 1, 0, 0]
        with pytest.raises(ValueError, match="calendar"):
            env.set_forecast_price_release_steps([np.nan])


def test_fault_window_uses_global_event_clock_and_remains_bounded(tmp_path):
    schema = disturbed(tmp_path, [{"start_time_step": 3, "end_time_step": 3}])
    with closing(make({"signals": ALL, "hours": 1}, schema=schema, simulation_start_time_step=2,
                      simulation_end_time_step=6, episode_time_steps=5)) as env:
        env.reset()
        env.set_forecast_price_release_steps(np.arange(8) - 1)
        f = advance(env)[0]["forecasts"]
        assert f["published_price"][0].tolist() == [1, 1, 0, 0]
        assert f["valid"]["non_shiftable_kw"][0].tolist() == [0, 0, 0, 0]
        assert f["valid"]["non_shiftable_kw"][1].all()
        assert advance(env)[0]["forecasts"]["valid"]["non_shiftable_kw"].all()
