"""Public rolling forecasts are separate from the policy ABI."""

from pathlib import Path

import numpy as np
import pytest

from citylearn import CityLearnEnv
from citylearn.forecast import forecast_window


def window(**kwargs):
    row = np.arange(205, dtype=float)
    data = dict(
        issue_step=100, steps=96, seconds_per_time_step=900,
        non_shiftable_kwh=row, solar_kwh=-row / 2, price_per_kwh=row / 100,
    )
    return forecast_window(**{**data, **kwargs})


def test_settled_window_repeats_without_using_current_or_future_meters():
    values = np.arange(205, dtype=float)
    values[100:] = 9999
    result = window(steps=193, non_shiftable_kwh=values, solar_kwh=values)
    expected = 4 * (4 + np.arange(193) % 96)
    np.testing.assert_array_equal(result.non_shiftable_kw, expected)
    np.testing.assert_array_equal(result.solar_kw, expected)
    assert result.steps.tolist() == list(range(100, 293))
    assert result.price_per_kwh[0] == 1
    assert result.published_price.sum() == 1
    assert result.price_per_kwh[-1] == 0.04


def test_arbitrary_grid_and_cold_start_after_admission():
    empty = window(meter_history_start_step=100)
    assert np.isnan(empty.non_shiftable_kw).all() and np.isnan(empty.solar_kw).all()
    result = window(steps=5, seconds_per_time_step=1800, persistence_period_seconds=7200,
                    meter_history_start_step=98)
    np.testing.assert_array_equal(result.non_shiftable_kw, [198, 198, 196, 198, 198])
    np.testing.assert_array_equal(result.solar_kw, [99, 99, 98, 99, 99])
    np.testing.assert_allclose(result.price_per_kwh, [1.00, 0.97, 0.98, 0.99, 0.96])


def test_perfect_load_does_not_reveal_unpublished_prices_or_pad_future_truth():
    releases = np.full(205, np.nan)
    releases[202:205] = [200, 201, 202]
    result = window(issue_step=201, steps=6, method="actual_future", price_release_steps=releases)
    np.testing.assert_array_equal(result.non_shiftable_kw, [804, 808, 812, 816, np.nan, np.nan])
    np.testing.assert_array_equal(result.solar_kw, [402, 404, 406, 408, np.nan, np.nan])
    assert result.published_price.tolist() == [True, True, True, False, False, False]
    np.testing.assert_allclose(result.price_per_kwh, [2.01, 2.02, 2.03, 1.08, 1.09, 1.10])


@pytest.mark.parametrize("kwargs", [
    {"steps": 0}, {"steps": 1.5}, {"steps": True}, {"issue_step": -1},
    {"issue_step": 205}, {"meter_history_start_step": 101}, {"method": "future"},
    {"seconds_per_time_step": 0}, {"persistence_period_seconds": np.nan},
    {"price_release_steps": [0]}, {"solar_kwh": np.zeros((205, 1))},
])
def test_invalid_contract(kwargs):
    with pytest.raises(ValueError):
        window(**kwargs)


@pytest.mark.parametrize("interface", ["flat", "entity"])
def test_environment_window_is_opt_in_and_does_not_mutate_episode(interface, tmp_path):
    schema = Path(__file__).parent / "data/minute_ev_demo/schema.json"
    env = CityLearnEnv(str(schema), episode_time_steps=6, interface=interface, offline=True,
                       render_directory=tmp_path, render_mode="none", central_agent=False)
    try:
        env.reset(seed=0)
        site = env.buildings[0].name
        before = repr(env.observation_space)
        assert np.isnan(env.forecast_window(site, 3).non_shiftable_kw).all()
        with pytest.raises(KeyError):
            env.forecast_window("absent", 1)
        result = env.forecast_window(site, 3, method="actual_future")
        np.testing.assert_allclose(result.non_shiftable_kw, [4.8, 4.4, 4.0])
        result.non_shiftable_kw[:] = -1
        assert env.time_step == 0 and repr(env.observation_space) == before
        if interface == "flat":
            env.step([[0.0] * len(names) for names in env.action_names])
            np.testing.assert_allclose(env.forecast_window(site, 3).non_shiftable_kw, [4.8] * 3)
            env.reset(seed=0)
            assert np.isnan(env.forecast_window(site, 3).non_shiftable_kw).all()
    finally:
        env.close()
