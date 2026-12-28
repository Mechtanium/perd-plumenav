"""The page of PlumeNav Leak Finder, with the settings on the left and the results on the right.

The task in the sidebar chooses between a simulated mission, the estimate from a flight log and the benchmark of the search strategies.
"""

import json

import perdlit as pl

from workflow import estimate_flight_log, run_benchmark, simulate_mission

PLATFORMS = ["multirotor", "fixedwing"]
STRATEGIES = ["infotaxis", "entrotaxis", "cast_surge", "lawnmower", "mass_balance"]
SEARCHERS = ["infotaxis", "entrotaxis", "cast_surge", "lawnmower"]
LOG_HELP = (
    "A JSON list of records, one per reading, with t_s (s), x_m and y_m (m east and north of any origin) or lat and "
    "lon (degrees), z_m (m above ground), ch4_ppm (ppm) and, if known, wind_speed_mps (m/s) and wind_from_deg "
    "(degrees from north that the wind blows from). tools/to_json.py in the workflow's repository makes one from a "
    "CSV file."
)
BENCHMARK_TEXT = (
    "Benchmark of the original on 50 held-out multirotor scenarios (seeds 1000 to 1049): infotaxis localised **94 %** "
    "of leaks (95 % interval 84 to 98 %) in a median 169 s. The simplest search, a lawnmower survey, localised **0 %** "
    "in 15 min, cast and surge 30 % and Entrotaxis 40 %. For the rate, the mass balance curtain came within a median "
    "factor of 1.31 of the truth, against 1.15 for infotaxis. On the fixed-wing, Entrotaxis (90 %) and infotaxis (86 %) "
    "tie. In 6 % of multirotor searches infotaxis stops confidently in the wrong place, and its 90 % interval of the "
    "rate covers the truth in only 72 % of localised missions."
)


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The charts fill in as the readings arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.0f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


def last_result(run: pl.Run) -> dict | None:
    rows = [o for o in run.outputs if isinstance(o, (list, tuple)) and o and o[0] == "result"]
    return json.loads(rows[-1][9]) if rows else None


def show_estimate(run: pl.Run, known_truth: bool) -> None:
    """The metrics, the map and the charts of a mission or a flight log."""
    a, b, c, d = pl.columns(4)
    a.metric("Estimated rate (kg/h)", run, field=5, fmt=".2f", where=(0, "result"))
    b.metric("Position spread (m)", run, field=7, fmt=".1f", where=(0, "step"))
    c.metric("Time (s)", run, field=1, fmt=".0f", where=(0, "step"))
    if known_truth:
        d.metric("Distance to the leak (m)", run, field=4, fmt=".1f", where=(0, "result"))
    else:
        d.metric("Readings", len([o for o in run.outputs if o and o[0] == "step"]))
    result = last_result(run)
    if result:
        lo, hi = result["q_ci90"]
        words = f"The search **{'stopped by its own test' if result['converged'] else 'did not become confident'}**. "
        words += f"The leak is estimated at x = {result['est_x']:.1f} m, y = {result['est_y']:.1f} m"
        if "est_lat" in result:
            words += f" (latitude {result['est_lat']}, longitude {result['est_lon']})"
        words += f", with a rate of {result['q_kgph']:.2f} kg/h and a 90 % interval of {lo:.2f} to {hi:.2f} kg/h."
        if result.get("true_q_kgph") is not None:
            words += (f" The true leak lies at x = {result['true_x']:.1f} m, y = {result['true_y']:.1f} m, with "
                      f"{result['true_q_kgph']:.2f} kg/h.")
        if "mass_balance_q_kgph" in result:
            words += f" The mass balance curtain gives {result['mass_balance_q_kgph']:.2f} kg/h."
        pl.markdown(words)
    left, right = pl.columns([1.1, 1])
    with left:
        pl.image(run, field=9, where=(0, "picture"), caption="Flight path coloured by methane, posterior samples in blue")
    with right:
        pl.line_chart(run, x=1, y=7, where=(0, "step"), labels=["time (s)", "position spread (m)"], y_scale="log",
                      height=200, key="spread")
        pl.line_chart(run, x=1, y=8, where=(0, "step"), labels=["time (s)", "median rate (kg/h)"], y_scale="log",
                      height=200, key="rate")
        pl.line_chart(run, x=1, y=4, where=(0, "step"), labels=["time (s)", "CH₄ enhancement (ppm)"], height=200,
                      key="ppm")


# --------------------------------------------------------------------- sidebar
with pl.sidebar:
    pl.header("Task")
    task = pl.radio("Task", ["Simulated mission", "My flight log", "Benchmark"], key="task")
    data = None
    if task == "Simulated mission":
        platform = pl.selectbox("Aircraft", PLATFORMS, key="platform")
        strategy = pl.selectbox("Search strategy", STRATEGIES, key="strategy")
        seed = pl.number_input("Scenario seed", 0, 2**31 - 1, 1025, 1, key="seed",
                               help="Fixes the leak, the weather and the plume. Seeds 1000 to 1049 are the held-out scenarios.")
        run_seed = pl.number_input("Run seed", 0, 2**31 - 1, 0, 1, key="run_seed",
                                   help="0 keeps the random draws of the published benchmark. Other values change the particles and the planner.")
        with pl.expander("Estimator"):
            particles = pl.number_input("Particles", 200, 20000, 4000, 500, key="particles")
            max_time = pl.number_input("Flight budget (s), 0 for the aircraft's own", 0, 3600, 0, 60, key="max_time")
    elif task == "My flight log":
        source = pl.radio("Log", ["Simulated example", "My file"], key="source")
        if source == "My file":
            data = pl.get_data("Flight log", type="json", key="log", help=LOG_HELP)
        else:
            example_strategy = pl.selectbox("Example flight", SEARCHERS, 3, key="example_strategy")
            example_seed = pl.number_input("Example scenario seed", 0, 2**31 - 1, 1025, 1, key="example_seed")
        stability = pl.selectbox("Pasquill stability class", ["A", "B", "C", "D", "E", "F"], 3, key="stability",
                                 help="A is very unstable (sunny, light wind), D neutral (overcast or windy), F very stable (clear night). The simulated example uses its own class.")
        log_platform = pl.selectbox("Aircraft type", PLATFORMS, key="log_platform",
                                    help="Sets the outlier scale of the likelihood and the stopping rule of that aircraft in the original.")
        with pl.expander("Prior and readings"):
            margin = pl.number_input("Search margin around the flight (m)", 0, 5000, 50, 10, key="margin")
            background = pl.number_input("Background CH₄ (ppm), 0 for automatic", 0.0, 1000.0, 0.0, 0.01, key="background")
            wind_speed = pl.number_input("Wind speed for records without one (m/s)", 0.0, 30.0, 0.0, 0.5, key="wind_speed")
            wind_from = pl.number_input("Wind from (degrees) for records without one, -1 for none", -1.0, 360.0, -1.0, 5.0,
                                        key="wind_from")
            q_min = pl.number_input("Smallest rate (kg/h)", 0.01, 10000.0, 0.3, 0.1, key="q_min")
            q_max = pl.number_input("Largest rate (kg/h)", 1.0, 100000.0, 500.0, 10.0, key="q_max")
            log_particles = pl.number_input("Particles", 200, 20000, 4000, 500, key="log_particles")
    else:
        bench_platform = pl.selectbox("Aircraft", PLATFORMS, key="bench_platform")
        chosen = [s for s in STRATEGIES if pl.checkbox(s, s in ("infotaxis", "lawnmower"), key=f"use_{s}")]
        first_seed = pl.number_input("First seed", 0, 2**31 - 1000, 1000, 1, key="first_seed",
                                     help="Seeds 1000 to 1049 are the held-out scenarios of the original.")
        n_scenarios = pl.number_input("Scenarios", 1, 200, 10, 1, key="n_scenarios")
        bench_run_seed = pl.number_input("Run seed", 0, 2**31 - 1, 0, 1, key="bench_run_seed")

# ------------------------------------------------------------------------ page
pl.title("PlumeNav Leak Finder")
pl.markdown(
    "A drone with a methane analyser and an anemometer looks for a leak and measures its rate. A particle filter weighs "
    "hypotheses of the leak's position, height and rate and of the error of the wind direction, and an information-seeking "
    "planner chooses where to fly next. The method is PlumeNav by Murad, tested here on its own plume simulator. It has "
    "not yet been tested on field data."
)

if task == "Simulated mission":
    run = pl.button(
        "Fly the mission",
        callable=simulate_mission,
        kwargs={"platform": platform, "strategy": strategy, "seed": seed, "run_seed": run_seed,
                "n_particles": particles, "max_time": max_time},
        key="fly",
    )
    run_line(run, "An infotaxis mission takes 5 to 30 s. A search that never becomes confident flies the whole budget and takes up to 2 min.")
    show_estimate(run, known_truth=True)
    pl.caption(BENCHMARK_TEXT)

elif task == "My flight log":
    kwargs = {"stability": stability, "platform": log_platform, "site_margin": margin, "background_ppm": background,
              "wind_speed": wind_speed, "wind_from_deg": wind_from, "q_min_kgph": q_min, "q_max_kgph": q_max,
              "n_particles": log_particles}
    if data is not None:
        kwargs["data"] = data
    else:
        kwargs.update({"example_strategy": example_strategy, "example_seed": example_seed})
    waiting = source == "My file" and data is None
    run = pl.button("Estimate the leak", callable=estimate_flight_log, kwargs=kwargs, key="estimate", disabled=waiting)
    run_line(run, "Choose a file with Flight log in the sidebar to begin." if waiting else
             "The estimate takes about 5 s per 1,000 one-second readings.")
    pl.markdown(
        "The estimator reads the whole log at once and does not plan the flight. On 50 held-out simulated lawnmower "
        "surveys it placed the leak a median **13.8 m** from the truth, and within 10 m in 32 % of them. The simple "
        "benchmark, the position of the strongest reading, was a median 54.7 m off and never within 10 m. Readings "
        "that a planner gathered do better (see Simulated mission)."
    )
    show_estimate(run, known_truth=data is None)

else:
    total = max(1, len(chosen)) * n_scenarios
    run = pl.button(
        "Run the benchmark",
        callable=run_benchmark,
        kwargs={"platform": bench_platform, "strategies": ",".join(chosen), "first_seed": first_seed,
                "n_scenarios": n_scenarios, "run_seed": bench_run_seed},
        key="benchmark",
        deadline_s=12 * 3600,
        disabled=not chosen,
    )
    run_line(run, f"{total} missions. A multirotor mission takes 3 to 30 s, and one that flies its whole budget up to 2 min.")
    pl.progress(run, total=total, field=1, where=(0, "mission"))
    pl.bar_chart(run, x=9, y=2, where=(0, "summary"), labels=["strategy", "share localised"])
    pl.feed(run, fields=[9, 2, 3, 4, 5, 6, 7, 8], where=(0, "summary"),
            labels=["strategy", "localised", "95 % low", "95 % high", "confidently wrong", "median time (s)",
                    "median error (m)", "Q error factor"], key="summaries",
            empty="The summary of a strategy appears after its last mission.")
    pl.feed(run, fields=[9, 2, 3, 4, 5, 6, 7, 8], where=(0, "mission"),
            labels=["mission", "localised", "converged", "error (m)", "end (s)", "Q (kg/h)", "true Q (kg/h)", "flight (km)"],
            key="missions")
    pl.markdown(BENCHMARK_TEXT)
