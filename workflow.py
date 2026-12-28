"""PlumeNav Leak Finder as a PERD workflow.

Three streaming operations and one quick one serve the method of Murad's PlumeNav, which lives in ``plumenav/`` and ``leak_finder.py``.

- ``simulate_mission`` flies a simulated drone to a methane leak and streams its estimate after each one-second reading.
- ``estimate_flight_log`` runs the Bayesian source term estimator over a flight log from PERD's file manager, or over a simulated example log.
- ``run_benchmark`` flies search strategies over the held-out scenarios of the original and summarises the share of leaks localised.
- ``estimate_readings`` takes a stream of readings and returns the estimate as JSON text.
- ``live_estimate`` answers a stream of raw readings with the estimate after each second, as on board a drone.
- ``scenario_info`` describes a simulated scenario without flying it.

The output streams of the first three carry rows of ten fields, ``(kind, a, b, c, d, e, f, g, h, text)``, where field 0 names the kind and the docstrings of the operations name the other fields.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from collections.abc import AsyncIterator, Callable
from typing import Any

from perd_worker import WorkflowData, WorkflowStreamInput, WorkflowStreamOutput, workflow

Row = tuple[str, float, float, float, float, float, float, float, float, str]


class _Stopped(Exception):
    """The caller cancelled the job."""


async def _stream(work: Callable[[Callable[[Row], None], Callable[[], bool]], None]) -> AsyncIterator[Row]:
    """Run ``work(emit, stopped)`` in a thread and yield the rows it emits, so the worker stays responsive."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def emit(row: Row) -> None:
        if cancelled.is_set():
            raise _Stopped()
        loop.call_soon_threadsafe(queue.put_nowait, row)

    def run() -> None:
        try:
            work(emit, cancelled.is_set)
        except _Stopped:
            pass
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(run))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _num(value: float | None) -> float:
    """A finite float for a stream field, with -1 for an unknown value."""
    if value is None or not math.isfinite(value):
        return -1.0
    return float(value)


def _row(kind: str, *values: Any) -> Row:
    """A stream row with plain Python floats, as the contract of the operation requires."""
    *numbers, text = values
    return (kind, *(float(v) for v in numbers), str(text))


def _step_row(step: Any) -> Row:
    return _row("step", step.t, step.x, step.y, step.ppm, step.est_x, step.est_y, step.spread, step.q_kgph, "")


def _result_row(outcome: Any) -> Row:
    return _row("result", outcome.t_end, outcome.est_x, outcome.est_y, _num(outcome.pos_error), outcome.q_kgph,
            outcome.q_ci90[0], outcome.q_ci90[1], _num(outcome.true_q_kgph), json.dumps(outcome.summary()))


@workflow.output_stream
async def simulate_mission(
    platform: str = "multirotor",
    strategy: str = "infotaxis",
    seed: int = 1025,
    run_seed: int = 0,
    n_particles: int = 4000,
    max_time: float = 0.0,
) -> WorkflowStreamOutput[str, float, float, float, float, float, float, float, float, str]:
    """Fly one simulated mission to a methane leak and stream the estimate.

    ``platform`` is ``multirotor`` (300 m site, leaks of 1 to 30 kg/h, 15 min battery) or ``fixedwing`` (1 km block, 30 to 400 kg/h, 30 min). ``strategy`` is ``infotaxis``, ``entrotaxis``, ``cast_surge``, ``lawnmower`` or ``mass_balance``. ``seed`` fixes the leak, the weather and the plume, and ``run_seed`` 0 keeps the random streams of the published benchmark. ``max_time`` 0 keeps the flight budget of the platform.

    - ``("step", t s, x m, y m, CH4 enhancement ppm, estimated x m, estimated y m, position spread m, median Q kg/h, "")``
    - ``("result", end s, estimated x m, estimated y m, error m, median Q kg/h, Q 5 % kg/h, Q 95 % kg/h, true Q kg/h, JSON)``
    - ``("picture", 0, 0, 0, 0, 0, 0, 0, 0, PNG data URI)``
    """
    import leak_finder as lf

    lf.check_choice("platform", platform, lf.PLATFORMS)
    lf.check_choice("strategy", strategy, lf.STRATEGIES)
    lf.check_range("seed", seed, 0, 2**31 - 1)
    lf.check_range("run_seed", run_seed, 0, 2**31 - 1)
    lf.check_range("n_particles", n_particles, 200, 20_000)
    lf.check_range("max_time", max_time, 0, 3600)

    def work(emit: Callable[[Row], None], stopped: Callable[[], bool]) -> None:
        outcome = lf.simulate(platform, strategy, seed, run_seed, n_particles, max_time,
                              on_step=lambda s: emit(_step_row(s)))
        emit(_result_row(outcome))
        label = f"{platform}, {strategy}, seed {seed}: error {outcome.pos_error:.1f} m after {outcome.t_end:.0f} s"
        emit(("picture", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, lf.mission_picture(outcome, label)))

    async for row in _stream(work):
        yield row


def _report_mission(run: Any, distance_label: str) -> None:
    import perdlit as pl

    results = [o for o in run.outputs if isinstance(o, (list, tuple)) and o and o[0] == "result"]
    with pl.cell(1, 1, width=3, height=2):
        pl.metric("Estimated rate (kg/h)", run, field=5, fmt=".2f", where=(0, "result"))
    with pl.cell(4, 1, width=3, height=2):
        pl.metric(distance_label, run, field=4, fmt=".1f", where=(0, "result"))
    with pl.cell(7, 1, width=3, height=2):
        pl.metric("Time (s)", run, field=1, fmt=".0f", where=(0, "result"))
    with pl.cell(10, 1, width=3, height=2):
        pl.metric("True rate (kg/h)", run, field=8, fmt=".2f", where=(0, "result"))
    with pl.cell(1, 3, width=6, height=7):
        pl.image(run, field=9, where=(0, "picture"), caption="Flight, readings, posterior samples and estimate")
    with pl.cell(7, 3, width=6, height=4):
        pl.line_chart(run, x=1, y=7, where=(0, "step"), labels=["time (s)", "position spread (m)"], y_scale="log")
    with pl.cell(7, 7, width=6, height=3):
        pl.line_chart(run, x=1, y=8, where=(0, "step"), labels=["time (s)", "median Q (kg/h)"], y_scale="log")
    with pl.cell(1, 10, width=12, height=2):
        if results:
            s = json.loads(results[-1][9])
            pl.markdown(
                f"Converged **{s.get('converged')}**, 90 % interval of Q {s['q_ci90'][0]:.2f} to {s['q_ci90'][1]:.2f} kg/h, "
                f"{s.get('n_readings')} readings. -1 marks a value that is unknown for a real flight log."
            )
        else:
            pl.caption("The run left no result.")
    with pl.cell(1, 12, width=12, height=2):
        pl.caption(
            "Benchmark of the original on 50 held-out multirotor scenarios: infotaxis localised 94 % of leaks in a median "
            "169 s, against 0 % for a lawnmower survey and 30 % for cast and surge. The mass balance curtain sizes leaks "
            "within a median factor of 1.31, against 1.15 for infotaxis."
        )


@workflow.result(simulate_mission, title="Simulated leak search", columns=12)
def report_mission(run: Any) -> None:
    _report_mission(run, "Distance to the leak (m)")


@workflow.output_stream
async def estimate_flight_log(
    stability: str = "D",
    platform: str = "multirotor",
    site_margin: float = 50.0,
    background_ppm: float = 0.0,
    wind_speed: float = 0.0,
    wind_from_deg: float = -1.0,
    q_min_kgph: float = 0.3,
    q_max_kgph: float = 500.0,
    n_particles: int = 4000,
    seed: int = 0,
    example_strategy: str = "lawnmower",
    example_seed: int = 1025,
    data: WorkflowData = None,
) -> WorkflowStreamOutput[str, float, float, float, float, float, float, float, float, str]:
    """Locate a methane leak and estimate its rate from a flight log, with the source term estimator alone.

    ``data`` is a JSON list of records with ``t_s`` (s), a position as ``x_m`` and ``y_m`` (m east and north) or as ``lat`` and ``lon`` (degrees), ``z_m`` (m above ground), ``ch4_ppm`` (ppm) and, if known, ``wind_speed_mps`` (m/s) and ``wind_from_deg`` (degrees from north the wind blows from). Readings are averaged to one second. ``wind_speed`` and ``wind_from_deg`` stand in for a record without wind, and ``background_ppm`` 0 takes the 10th percentile of the readings. ``stability`` is the Pasquill class A to F. The leak is looked for in the box around the flight grown by ``site_margin`` m. Without ``data`` the simulator flies ``example_strategy`` on scenario ``example_seed`` and the truth is known.

    - ``("step", t s, x m, y m, enhancement ppm, estimated x m, estimated y m, position spread m, median Q kg/h, "")``
    - ``("result", end s, estimated x m, estimated y m, error m or -1, median Q kg/h, Q 5 % kg/h, Q 95 % kg/h, true Q kg/h or -1, JSON)``
    - ``("picture", 0, 0, 0, 0, 0, 0, 0, 0, PNG data URI)``
    """
    import leak_finder as lf

    lf.check_choice("stability", stability, lf.STABILITY)
    lf.check_choice("platform", platform, lf.PLATFORMS)
    lf.check_range("background_ppm", background_ppm, 0, 1000)
    lf.check_range("wind_speed", wind_speed, 0, 30)
    lf.check_range("wind_from_deg", wind_from_deg, -1, 360)
    lf.check_range("seed", seed, 0, 2**31 - 1)
    lf.check_choice("example_strategy", example_strategy, lf.SEARCHERS)
    lf.check_range("example_seed", example_seed, 0, 2**31 - 1)

    def work(emit: Callable[[Row], None], stopped: Callable[[], bool]) -> None:
        scenario = None
        if data is None:
            records, scenario = lf.log_of_mission(platform, example_strategy, example_seed)
            log = lf.read_log(records)
            stab = scenario.stability
        else:
            log = lf.read_log(data.records(), background_ppm, wind_speed, wind_from_deg)
            stab = stability
        outcome = lf.estimate_log(log, stab, platform, site_margin, q_min_kgph, q_max_kgph, n_particles, seed,
                                  on_step=lambda s: emit(_step_row(s)), stop=stopped)
        if scenario is not None:
            outcome = lf.score(outcome, scenario)
            outcome.extra["example"] = f"{platform} {example_strategy} seed {example_seed}"
        emit(_result_row(outcome))
        label = f"Flight log, {len(log)} one-second readings, class {stab}"
        emit(("picture", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, lf.mission_picture(outcome, label)))

    async for row in _stream(work):
        yield row


@workflow.result(estimate_flight_log, title="Leak estimate from a flight log", columns=12)
def report_log(run: Any) -> None:
    _report_mission(run, "Distance to the leak (m)")


def _mission_row(index: int, o: Any) -> Row:
    return _row("mission", index, float(bool(o.success)), float(bool(o.converged)), _num(o.pos_error), o.t_end,
            o.q_kgph, _num(o.true_q_kgph), _num(o.flight_km), f"{o.extra['strategy']} seed {o.extra['seed']}")


def _summary_row(s: Any) -> Row:
    return _row("summary", s.n, s.localised, s.ci_lo, s.ci_hi, s.confidently_wrong, _num(s.t_median),
            _num(s.err_median), _num(s.q_factor_median), s.strategy)


@workflow.output_stream
async def run_benchmark(
    platform: str = "multirotor",
    strategies: str = "infotaxis,lawnmower",
    first_seed: int = 1000,
    n_scenarios: int = 10,
    run_seed: int = 0,
    n_particles: int = 4000,
) -> WorkflowStreamOutput[str, float, float, float, float, float, float, float, float, str]:
    """Fly search strategies over seeded scenarios and summarise them as the original does.

    ``strategies`` is a comma-separated list of ``infotaxis``, ``entrotaxis``, ``cast_surge``, ``lawnmower`` and ``mass_balance``. Seeds 1000 to 1049 are the held-out scenarios of the original, whose parameters were tuned on seeds 1 to 16. A mission is localised when the search stops by its own test with the leak inside the success radius (10 m for the multirotor, 40 m for the fixed-wing).

    - ``("mission", number, localised 0 or 1, converged 0 or 1, error m, end s, median Q kg/h, true Q kg/h, flight km, "strategy seed N")``
    - ``("summary", missions, share localised, 95 % low, 95 % high, share confidently wrong, median time s, median error m, median Q error factor, strategy)``
    """
    import leak_finder as lf

    lf.check_choice("platform", platform, lf.PLATFORMS)
    names = [s.strip() for s in strategies.split(",") if s.strip()]
    if not names:
        raise ValueError("strategies is empty. Name one or more of " + ", ".join(lf.STRATEGIES) + ".")
    for name in names:
        lf.check_choice("strategies", name, lf.STRATEGIES)
    lf.check_range("first_seed", first_seed, 0, 2**31 - 1000)
    lf.check_range("n_scenarios", n_scenarios, 1, 200)
    lf.check_range("run_seed", run_seed, 0, 2**31 - 1)
    lf.check_range("n_particles", n_particles, 200, 20_000)
    seeds = range(int(first_seed), int(first_seed) + int(n_scenarios))

    def work(emit: Callable[[Row], None], stopped: Callable[[], bool]) -> None:
        index = 0
        for kind, item in lf.benchmark(platform, names, seeds, run_seed, n_particles):
            if kind == "mission":
                index += 1
                emit(_mission_row(index, item))
            else:
                emit(_summary_row(item))

    async for row in _stream(work):
        yield row


@workflow.result(run_benchmark, title="Search strategy benchmark", columns=12)
def report_benchmark(run: Any) -> None:
    import perdlit as pl

    summaries = [o for o in run.outputs if isinstance(o, (list, tuple)) and o and o[0] == "summary"]
    with pl.cell(1, 1, width=12, height=4):
        pl.bar_chart(run, x=9, y=2, where=(0, "summary"), labels=["strategy", "share localised"])
    with pl.cell(1, 5, width=12, height=5):
        rows = [
            {"strategy": s[9], "missions": int(s[1]), "localised": f"{100 * s[2]:.0f} %",
             "95 % interval": f"{100 * s[3]:.0f} to {100 * s[4]:.0f} %", "confidently wrong": f"{100 * s[5]:.0f} %",
             "median time (s)": "n/a" if s[6] < 0 else f"{s[6]:.0f}", "median error (m)": "n/a" if s[7] < 0 else f"{s[7]:.1f}",
             "Q error factor": "n/a" if s[8] < 0 else f"{s[8]:.2f}"}
            for s in summaries
        ]
        if rows:
            pl.table(rows)
        else:
            pl.caption("The run left no summary.")
    with pl.cell(1, 10, width=12, height=4):
        pl.feed(run, fields=[9, 2, 4, 5, 6, 7], where=(0, "mission"),
                labels=["mission", "localised", "error (m)", "end (s)", "Q (kg/h)", "true Q (kg/h)"])
    with pl.cell(1, 14, width=12, height=2):
        pl.caption(
            "Published on seeds 1000 to 1049 (multirotor): infotaxis 94 %, Entrotaxis 40 %, cast and surge 30 % and "
            "lawnmower 0 % localised. Fixed-wing: infotaxis 86 %, Entrotaxis 90 %, cast and surge 70 %, lawnmower 16 %."
        )


@workflow.unary
async def scenario_info(platform: str = "multirotor", seed: int = 1025) -> str:
    """The leak, the weather and the launch point of a simulated scenario, as JSON text, without flying it."""
    import leak_finder as lf

    lf.check_choice("platform", platform, lf.PLATFORMS)
    lf.check_range("seed", seed, 0, 2**31 - 1)
    s = lf.sample_scenario(platform, int(seed))
    return json.dumps({
        "platform": platform, "seed": int(seed), "leak_x_m": round(s.source.x, 2), "leak_y_m": round(s.source.y, 2),
        "leak_height_m": round(s.source.z, 2), "q_kgph": round(s.source.q_kgph, 3), "stability": s.stability,
        "wind_speed_mps": round(s.wind_speed, 2), "wind_from_deg": round(s.wind_from_deg, 1),
        "start_x_m": round(s.start[0], 1), "start_y_m": round(s.start[1], 1),
        "held_out": int(seed) in lf.HELD_OUT_SEEDS,
    })


READING_HELP = "(t s, x m east, y m north, z m above ground, CH4 ppm, wind speed m/s, wind from degrees)"


def _reading(item: Any) -> tuple[float, ...]:
    values = tuple(item) if isinstance(item, (list, tuple)) else ()
    if len(values) != 7:
        raise ValueError(f"A reading must have 7 numbers {READING_HELP}, and {item!r} does not.")
    try:
        return tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"The reading {item!r} holds a value that is not a number. Readings are {READING_HELP}.") from None


@workflow.input_stream
async def estimate_readings(
    readings: WorkflowStreamInput[float, float, float, float, float, float, float],
    x_min: float = -150.0,
    x_max: float = 150.0,
    y_min: float = -150.0,
    y_max: float = 150.0,
    stability: str = "D",
    platform: str = "multirotor",
    background_ppm: float = 1.95,
    n_particles: int = 4000,
    seed: int = 0,
) -> str:
    """Locate a leak from a stream of readings ``(t s, x m, y m, z m, CH4 ppm, wind speed m/s, wind from degrees)``.

    The leak is looked for in the box from ``x_min`` to ``x_max`` and ``y_min`` to ``y_max`` (m). Readings are averaged to one second and ``background_ppm`` is subtracted. The result is JSON text with the estimated position, the median rate and its 90 % interval in kg/h, the position spread in m and whether the posterior met the stopping rule of the aircraft.
    """
    import leak_finder as lf

    online = lf.OnlineEstimator((x_min, x_max, y_min, y_max), stability, platform, background_ppm,
                                n_particles=n_particles, seed=seed)
    rows = [_reading(item) async for item in readings]
    if len(rows) < 10:
        raise ValueError(f"The stream has {len(rows)} readings, and the estimator needs at least 10.")

    def work() -> str:
        for row in rows:
            online.add(*row)
        online.flush()
        return json.dumps(online.outcome().summary())

    return await asyncio.to_thread(work)


@workflow.bi_di
async def live_estimate(
    readings: WorkflowStreamInput[float, float, float, float, float, float, float],
    x_min: float = -150.0,
    x_max: float = 150.0,
    y_min: float = -150.0,
    y_max: float = 150.0,
    stability: str = "D",
    platform: str = "multirotor",
    background_ppm: float = 1.95,
    n_particles: int = 4000,
    seed: int = 0,
) -> WorkflowStreamOutput[float, float, float, float, float, float, float, bool]:
    """Estimate a leak live from raw readings ``(t s, x m, y m, z m, CH4 ppm, wind speed m/s, wind from degrees)``.

    The readings are averaged over one-second windows. After each window the answer is ``(t s, estimated x m, estimated y m, position spread m, median Q kg/h, Q 5 % kg/h, Q 95 % kg/h, converged)``, where converged says that the posterior has met the stopping rule of the aircraft for five seconds.
    """
    import leak_finder as lf

    online = lf.OnlineEstimator((x_min, x_max, y_min, y_max), stability, platform, background_ppm,
                                n_particles=n_particles, seed=seed)

    def answer(step: Any) -> tuple:
        numbers = (step.t, step.est_x, step.est_y, step.spread, step.q_kgph, step.q_lo, step.q_hi)
        return (*(float(v) for v in numbers), online.t_converged is not None)

    async for item in readings:
        step = await asyncio.to_thread(online.add, *_reading(item))
        if step is not None:
            yield answer(step)
    step = await asyncio.to_thread(online.flush)
    if step is not None:
        yield answer(step)
