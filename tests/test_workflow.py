"""The operations of the workflow, called as PERD calls them."""

import asyncio
import json

import pytest
from perd_worker import WorkflowData
from perd_worker.compiler import compile_contract
from perdlit._runs import Run
from perdlit.results import render

import leak_finder as lf
import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


async def feed(rows):
    for row in rows:
        yield row


def typed(op, rows):
    types = workflow.workflow.ops[op].output_item_types
    return all(tuple(type(v) for v in row) == types for row in rows)


def test_the_operations_compile_with_all_four_modes():
    assert compile_contract("plumenav", workflow.workflow) is not None
    modes = {name: op.mode for name, op in workflow.workflow.ops.items()}
    assert set(modes.values()) == {"unary", "input_stream", "output_stream", "bi_di"}


@pytest.fixture(scope="module")
def mission():
    return collect(workflow.simulate_mission(platform="multirotor", strategy="infotaxis", seed=1025))


def test_simulate_mission_streams_steps_a_result_and_a_picture(mission):
    assert typed("simulate_mission", mission)
    kinds = [row[0] for row in mission]
    assert kinds.count("step") == 169 and kinds[-2:] == ["result", "picture"]
    result = mission[-2]
    assert result[4] == pytest.approx(2.14, abs=0.05) and result[5] == pytest.approx(13.7, abs=0.05)
    summary = json.loads(result[9])
    assert summary["converged"] and summary["success"] and summary["strategy"] == "infotaxis"
    assert mission[-1][9].startswith("data:image/png;base64,")


def test_simulate_mission_checks_its_arguments():
    with pytest.raises(ValueError, match="strategy must be one of"):
        collect(workflow.simulate_mission(strategy="random"))
    with pytest.raises(ValueError, match="max_time must lie between"):
        collect(workflow.simulate_mission(max_time=-5))


def test_estimate_flight_log_runs_the_simulated_example():
    rows = collect(workflow.estimate_flight_log(example_strategy="infotaxis", example_seed=1003, n_particles=2000))
    assert typed("estimate_flight_log", rows)
    result = next(row for row in rows if row[0] == "result")
    assert 0 <= result[4] < 10.0 and result[8] > 0


def test_estimate_flight_log_reads_a_file_from_the_file_manager():
    records, scenario = lf.log_of_mission("multirotor", "infotaxis", 1010)
    data = WorkflowData.from_records(records)
    rows = collect(workflow.estimate_flight_log(stability=scenario.stability, data=data))
    result = next(row for row in rows if row[0] == "result")
    assert result[4] == -1.0 and result[8] == -1.0  # no truth for a file of the user's
    est = (result[2] - scenario.source.x) ** 2 + (result[3] - scenario.source.y) ** 2
    assert est ** 0.5 < 10.0


def test_estimate_flight_log_names_a_wrong_record():
    records = [{"t_s": float(i), "x_m": 0.0, "y_m": 0.0, "z_m": 5.0, "ch4_ppm": 2.0, "wind_speed_mps": 3.0,
                "wind_from_deg": 90.0} for i in range(20)]
    records[4]["ch4_ppm"] = "n/a"
    with pytest.raises(ValueError, match="Record 5 has ch4_ppm"):
        collect(workflow.estimate_flight_log(data=WorkflowData.from_records(records)))


def test_run_benchmark_streams_missions_and_a_summary():
    rows = collect(workflow.run_benchmark(strategies="infotaxis, mass_balance", first_seed=1003, n_scenarios=1))
    assert typed("run_benchmark", rows)
    assert [row[0] for row in rows] == ["mission", "summary", "mission", "summary"]
    info = rows[1]
    assert info[9] == "infotaxis" and info[1] == 1.0 and info[2] == 1.0
    assert rows[3][9] == "mass_balance" and rows[3][8] > 0
    with pytest.raises(ValueError, match="strategies must be one of"):
        collect(workflow.run_benchmark(strategies="infotaxis,zigzag"))


def test_scenario_info_describes_a_held_out_scenario():
    info = json.loads(asyncio.run(workflow.scenario_info(platform="multirotor", seed=1025)))
    assert info["held_out"] and info["q_kgph"] == pytest.approx(18.492, abs=1e-3)


@pytest.fixture(scope="module")
def readings():
    records, scenario = lf.log_of_mission("multirotor", "infotaxis", 1003)
    rows = [(r["t_s"], r["x_m"], r["y_m"], r["z_m"], r["ch4_ppm"], r["wind_speed_mps"], r["wind_from_deg"])
            for r in records]
    return rows, scenario


def test_estimate_readings_returns_the_estimate_as_json(readings):
    rows, scenario = readings
    out = json.loads(asyncio.run(workflow.estimate_readings(feed(rows), stability=scenario.stability)))
    assert ((out["est_x"] - scenario.source.x) ** 2 + (out["est_y"] - scenario.source.y) ** 2) ** 0.5 < 10.0
    assert out["n_readings"] == len(rows)
    with pytest.raises(ValueError, match="must have 7 numbers"):
        asyncio.run(workflow.estimate_readings(feed([(1.0, 2.0)] * 12)))


def test_live_estimate_answers_once_per_second(readings):
    rows, scenario = readings
    out = collect(workflow.live_estimate(feed(rows), stability=scenario.stability, n_particles=2000))
    assert len(out) == len(rows)
    assert typed("live_estimate", out)
    assert out[-1][3] < out[0][3]  # the spread shrinks


def test_the_results_lay_out_with_and_without_outputs(mission):
    for layout in workflow.workflow.results:
        empty = Run(id="e", button_id="e", label=layout.operation, state="done")
        assert render(layout, empty)
    layout = next(item for item in workflow.workflow.results if item.operation == "simulate_mission")
    full = Run(id="f", button_id="f", label="simulate_mission", state="done", outputs=list(mission))
    doc = json.loads(render(layout, full))
    assert len(doc["visuals"]) >= 8
