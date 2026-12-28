"""The method of the workflow, without PERD."""

import math

import numpy as np
import pytest

import leak_finder as lf
from plumenav import MissionConfig, run_mission, sample_scenario


@pytest.fixture(scope="module")
def example():
    """The example mission of the original README, multirotor infotaxis on seed 1025."""
    return lf.simulate("multirotor", "infotaxis", 1025)


def test_the_example_mission_of_the_readme_is_reproduced(example):
    # The README reports a stop after 2.8 min, 2.1 m from the leak, with 13.7 kg/h (90 % interval 11.0-16.7)
    # against 18.5 kg/h true.
    assert example.converged and example.success
    assert example.t_end == pytest.approx(169.0)
    assert example.pos_error == pytest.approx(2.14, abs=0.05)
    assert example.q_kgph == pytest.approx(13.7, abs=0.05)
    assert example.q_ci90[0] == pytest.approx(11.0, abs=0.05)
    assert example.q_ci90[1] == pytest.approx(16.7, abs=0.05)
    assert example.true_q_kgph == pytest.approx(18.49, abs=0.01)


def test_the_track_streams_one_step_per_second(example):
    assert len(example.track) == example.n_readings == 169
    assert [s.t for s in example.track[:3]] == pytest.approx([1.0, 2.0, 3.0])
    assert example.track[-1].spread < 4.0
    assert example.particles.shape == (400, 5)


def test_run_seed_zero_keeps_the_published_streams_and_other_seeds_change_them():
    scenario = sample_scenario("multirotor", 1003)
    original = run_mission(scenario, "infotaxis", MissionConfig(max_time=40))
    same = lf.simulate("multirotor", "infotaxis", 1003, run_seed=0, max_time=40)
    other = lf.simulate("multirotor", "infotaxis", 1003, run_seed=7, max_time=40)
    assert same.est_x == original.est_x and same.q_kgph == original.est_q_kgph
    assert other.est_x != original.est_x


def test_arguments_out_of_range_name_the_problem():
    with pytest.raises(ValueError, match="platform must be one of"):
        lf.simulate("helicopter")
    with pytest.raises(ValueError, match="n_particles must lie between"):
        lf.simulate(n_particles=10)


def test_read_log_averages_to_one_second_and_subtracts_the_background():
    records = [{"t_s": 0.1 * i, "x_m": float(i), "y_m": 0.0, "z_m": 5.0, "ch4_ppm": 2.0 + (i % 10 == 0),
                "wind_speed_mps": 3.0, "wind_from_deg": 270.0} for i in range(200)]
    log = lf.read_log(records, background_ppm=2.0)
    assert len(log) == 20
    assert log.ppm[0] == pytest.approx(0.1)
    assert log.x[0] == pytest.approx(4.5)
    assert log.wind_speed[0] == pytest.approx(3.0)
    assert log.wind_toward[0] == pytest.approx(0.0, abs=1e-9)  # from the west means toward the east


def test_read_log_converts_degrees_and_fills_in_the_wind():
    records = [{"t_s": float(i), "lat": 52.0 + 1e-5 * i, "lon": 4.0, "z_m": 5.0, "ch4_ppm": 2.0} for i in range(12)]
    log = lf.read_log(records, wind_speed=4.0, wind_from_deg=180.0)
    assert log.y[-1] == pytest.approx(11 * 1e-5 * math.pi / 180 * lf.EARTH_RADIUS_M)
    assert log.wind_toward[0] == pytest.approx(math.pi / 2)
    lat, lon = log.to_latlon(0.0, float(log.y[-1]))
    assert lat == pytest.approx(52.00011) and lon == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ch4_ppm": None}, "Record 3 has no value for ch4_ppm"),
        ({"z_m": "high"}, "Record 3 has z_m = 'high'"),
        ({"wind_speed_mps": 0.1}, "Record 3 has a wind speed of 0.1"),
        ({"wind_from_deg": None}, "Record 3 has no wind_from_deg"),
    ],
)
def test_read_log_names_the_wrong_record(change, message):
    records = [{"t_s": float(i), "x_m": 0.0, "y_m": 0.0, "z_m": 5.0, "ch4_ppm": 2.0, "wind_speed_mps": 3.0,
                "wind_from_deg": 90.0} for i in range(12)]
    records[2] = {**records[2], **change}
    with pytest.raises(lf.LogError, match=message):
        lf.read_log(records)


def test_a_short_log_is_refused():
    with pytest.raises(lf.LogError, match="at least 10"):
        lf.read_log([{"t_s": 0.0, "x_m": 0.0, "y_m": 0.0, "z_m": 5.0, "ch4_ppm": 2.0, "wind_speed_mps": 3.0,
                      "wind_from_deg": 0.0}])


def test_the_estimator_finds_the_leak_again_in_the_log_of_a_search():
    records, scenario = lf.log_of_mission("multirotor", "infotaxis", 1003)
    out = lf.score(lf.estimate_log(lf.read_log(records), stability=scenario.stability), scenario)
    assert out.pos_error < 10.0
    assert out.q_ci90[0] < scenario.source.q_kgph * 1.5 and out.q_ci90[1] > scenario.source.q_kgph / 1.5


def test_the_online_estimator_matches_the_log_estimate():
    records, scenario = lf.log_of_mission("multirotor", "infotaxis", 1010)
    log = lf.read_log(records, background_ppm=1.95)
    box = (log.x.min() - 50, log.x.max() + 50, log.y.min() - 50, log.y.max() + 50)
    online = lf.OnlineEstimator(box, scenario.stability, background_ppm=1.95)
    for r in records:
        online.add(r["t_s"], r["x_m"], r["y_m"], r["z_m"], r["ch4_ppm"], r["wind_speed_mps"], r["wind_from_deg"])
    online.flush()
    batch = lf.estimate_log(log, stability=scenario.stability)
    live = online.outcome()
    assert live.n_readings == batch.n_readings == len(records)
    assert math.hypot(live.est_x - batch.est_x, live.est_y - batch.est_y) == pytest.approx(0.0, abs=1e-6)
    assert math.hypot(live.est_x - scenario.source.x, live.est_y - scenario.source.y) < 10.0


def test_the_online_estimator_refuses_readings_out_of_order():
    online = lf.OnlineEstimator((-100, 100, -100, 100))
    online.add(5.0, 0, 0, 5, 2.0, 3.0, 90.0)
    with pytest.raises(ValueError, match="Send them in order"):
        online.add(4.0, 0, 0, 5, 2.0, 3.0, 90.0)
    with pytest.raises(ValueError, match="search box"):
        lf.OnlineEstimator((0, 0, 0, 10))


def test_summaries_follow_the_definitions_of_the_original():
    assert lf.wilson(47, 50) == pytest.approx((0.8378, 0.9794), abs=1e-4)

    def outcome(success, converged, err, q=10.0):
        return lf.Outcome(converged=converged, t_end=100.0, est_x=0, est_y=0, est_h=1, q_kgph=q, q_ci90=(5.0, 20.0),
                          spread=1, n_readings=100, true_q_kgph=10.0, pos_error=err, success=success,
                          t_converged=100.0 if converged else None, flight_km=1.0)

    s = lf.summarise("infotaxis", [outcome(True, True, 2.0), outcome(False, True, 30.0), outcome(False, False, 5.0)])
    assert s.localised == pytest.approx(1 / 3)
    assert s.confidently_wrong == pytest.approx(1 / 3)
    assert s.err_median == 2.0 and s.q_factor_median == pytest.approx(1.0) and s.q_ci_cover == 1.0


def test_the_picture_is_a_png_data_uri(example):
    uri = lf.mission_picture(example, "test")
    assert uri.startswith("data:image/png;base64,") and len(uri) > 10_000


def test_the_held_out_seeds_are_those_of_the_original():
    assert list(lf.HELD_OUT_SEEDS) == list(range(1000, 1050))
    assert np.isfinite(lf.sample_scenario("fixedwing", 1000).source.q_kgph)
