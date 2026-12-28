"""Methane leak localisation and quantification with PlumeNav, for use with or without PERD.

The module wraps the ``plumenav`` package of Murad (MIT licence) in three tasks.

- ``simulate`` flies one simulated mission of a multirotor or a fixed-wing aircraft against the puff plume simulator and reports the estimate after each one-second reading.
- ``estimate_log`` runs the same Bayesian source term estimator over a flight log of methane readings that a person brings, without the planner.
- ``benchmark`` flies a strategy over many seeded scenarios and summarises the share of leaks localised, as in the README of the original.

All positions are in metres east (x) and north (y) of a local origin, heights in metres above ground, methane in ppm, wind speeds in m/s, wind directions in degrees clockwise from north that the wind blows from, and emission rates in kg/h.
"""

from __future__ import annotations

import base64
import io
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from plumenav.estimation import IQ, IX, IY, ForwardModel, Prior, SourceTermEstimator
from plumenav.mission import MissionConfig, MissionResult, run_mission
from plumenav.scenarios import PROFILES, STRATEGIES, Scenario, likelihood_for, sample_scenario
from plumenav.units import math_toward_to_met_from, met_from_to_math_toward

PLATFORMS = tuple(sorted(PROFILES))
SEARCHERS = ("infotaxis", "entrotaxis", "cast_surge", "lawnmower")
STABILITY = ("A", "B", "C", "D", "E", "F")
#: Seeds of the held-out benchmark of the original. Its parameters were tuned on seeds 1 to 16.
HELD_OUT_SEEDS = range(1000, 1050)
#: Fields of a flight log record. Position is either x_m and y_m or lat and lon.
LOG_FIELDS = ("t_s", "x_m", "y_m", "lat", "lon", "z_m", "ch4_ppm", "wind_speed_mps", "wind_from_deg")
EARTH_RADIUS_M = 6_371_000.0
MAX_LOG_READINGS = 20_000


# ---------------------------------------------------------------- simulation
@dataclass
class Step:
    """One assimilated one-second reading and the estimate after it."""

    t: float
    x: float
    y: float
    z: float
    ppm: float
    est_x: float
    est_y: float
    spread: float
    q_kgph: float
    q_lo: float
    q_hi: float


@dataclass
class Outcome:
    """The answer of a mission or of a flight log, with the truth when it is known."""

    converged: bool
    t_end: float
    est_x: float
    est_y: float
    est_h: float
    q_kgph: float
    q_ci90: tuple[float, float]
    spread: float
    n_readings: int
    true_x: float | None = None
    true_y: float | None = None
    true_q_kgph: float | None = None
    pos_error: float | None = None
    success: bool | None = None
    t_converged: float | None = None
    flight_km: float | None = None
    particles: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)), repr=False)
    track: list[Step] = field(default_factory=list, repr=False)
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        """The plain numbers of the outcome, for JSON."""
        keys = ("converged", "t_end", "est_x", "est_y", "est_h", "q_kgph", "spread", "n_readings", "true_x", "true_y",
                "true_q_kgph", "pos_error", "success", "t_converged", "flight_km")
        out: dict[str, Any] = {}
        for key in keys:
            value = getattr(self, key)
            out[key] = round(value, 3) if isinstance(value, float) else value
        out["q_ci90"] = [round(self.q_ci90[0], 3), round(self.q_ci90[1], 3)]
        out.update(self.extra)
        return out


def check_choice(name: str, value: str, choices: Iterable[str]) -> str:
    choices = tuple(choices)
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}.")
    return value


def check_range(name: str, value: float, low: float, high: float) -> float:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")
    return value


def simulate(
    platform: str = "multirotor",
    strategy: str = "infotaxis",
    seed: int = 1025,
    run_seed: int = 0,
    n_particles: int = 4000,
    max_time: float = 0.0,
    on_step: Callable[[Step], None] | None = None,
) -> Outcome:
    """Fly one mission and return its outcome.

    ``seed`` fixes the world, that is the leak, the weather, the launch point and the plume. ``run_seed`` 0 keeps the random streams of the published benchmark, and other values fly the same world with other particles and planner draws. ``max_time`` 0 keeps the flight budget of the platform.
    """
    check_choice("platform", platform, PLATFORMS)
    check_choice("strategy", strategy, STRATEGIES)
    check_range("seed", seed, 0, 2**31 - 1)
    check_range("run_seed", run_seed, 0, 2**31 - 1)
    check_range("n_particles", n_particles, 200, 20_000)
    check_range("max_time", max_time, 0, 3600)
    scenario = sample_scenario(platform, int(seed))
    cfg = MissionConfig(
        n_particles=int(n_particles),
        max_time=float(max_time) or None,
        run_seed=int(run_seed) or None,
    )
    track: list[Step] = []
    last: dict[str, Any] = {}

    def progress(t, pos, ppm, post, estimator) -> None:
        lo, hi = post.q_kgph_ci90
        step = Step(float(t), float(pos[0]), float(pos[1]), float(pos[2]), float(ppm), float(post.mean[IX]),
                    float(post.mean[IY]), post.position_spread, post.q_kgph_median, lo, hi)
        track.append(step)
        last["estimator"] = estimator
        if on_step is not None:
            on_step(step)

    result = run_mission(scenario, strategy, cfg, progress=progress)
    return _outcome_of(result, track, last.get("estimator"))


def _outcome_of(result: MissionResult, track: list[Step], estimator: SourceTermEstimator | None) -> Outcome:
    s = result.scenario
    particles = sample_particles(estimator, 400, seed=s.seed) if estimator is not None else np.zeros((0, 5))
    est_h = float(np.median(particles[:, 2])) if particles.size else float("nan")
    extra = {"platform": s.platform, "strategy": result.strategy, "seed": s.seed, "stability": s.stability,
             "wind_speed": round(s.wind_speed, 2), "wind_from_deg": round(s.wind_from_deg, 1),
             "success_radius": s.profile.success_radius}
    if result.mass_balance is not None:
        extra["mass_balance_q_kgph"] = round(result.mass_balance.q_kgph, 3)
    return Outcome(
        converged=result.converged, t_end=result.t_end, est_x=result.est_x, est_y=result.est_y, est_h=est_h,
        q_kgph=result.est_q_kgph, q_ci90=result.q_ci90, spread=result.position_spread,
        n_readings=result.n_measurements, true_x=s.source.x, true_y=s.source.y, true_q_kgph=s.source.q_kgph,
        pos_error=result.pos_error, success=result.converged and result.success, t_converged=result.t_converged,
        flight_km=result.flight_distance / 1000.0, particles=particles, track=track, extra=extra,
    )


def sample_particles(estimator: SourceTermEstimator, n: int, seed: int = 0) -> np.ndarray:
    """``n`` equally weighted posterior samples of (x, y, h, log10 Q, wind bias)."""
    w = estimator.weights
    rng = np.random.default_rng(seed)
    return estimator.particles[rng.choice(estimator.n, size=n, p=w / w.sum())].copy()


# ---------------------------------------------------------------- flight logs
@dataclass
class FlightLog:
    """One-second readings of a flight in local metres, ready for the estimator."""

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    ppm: np.ndarray  # enhancement above the background
    wind_speed: np.ndarray
    wind_toward: np.ndarray  # math angle (rad) of the direction the air moves to
    background_ppm: float
    origin: tuple[float, float] | None = None  # latitude and longitude of x = y = 0, for logs in degrees

    def __len__(self) -> int:
        return int(self.t.size)

    def to_latlon(self, x: float, y: float) -> tuple[float, float] | None:
        if self.origin is None:
            return None
        lat0, lon0 = self.origin
        lat = lat0 + math.degrees(y / EARTH_RADIUS_M)
        lon = lon0 + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))
        return lat, lon


class LogError(ValueError):
    """A flight log that the estimator cannot use, with the record and the reason."""


def _number(record: dict, name: str, index: int, required: bool = True) -> float | None:
    value = record.get(name)
    if value is None:
        if required:
            raise LogError(f"Record {index + 1} has no value for {name}. Add it, or drop the record.")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LogError(f"Record {index + 1} has {name} = {value!r}, and it must be a number.")
    if not math.isfinite(value):
        raise LogError(f"Record {index + 1} has {name} = {value}, and it must be finite.")
    return float(value)


def read_log(
    records: Iterable[dict],
    background_ppm: float = 0.0,
    wind_speed: float = 0.0,
    wind_from_deg: float = -1.0,
) -> FlightLog:
    """Check the records of a flight log and average them into one-second readings.

    The records carry ``t_s``, a position as ``x_m`` and ``y_m`` or as ``lat`` and ``lon``, ``z_m`` and ``ch4_ppm``, and may carry ``wind_speed_mps`` and ``wind_from_deg``. Where a record has no wind, ``wind_speed`` and ``wind_from_deg`` stand in. ``background_ppm`` 0 takes the 10th percentile of the readings as the background.
    """
    rows = []
    use_degrees = None
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise LogError(f"Record {index + 1} is not an object with named fields.")
        if index >= MAX_LOG_READINGS * 20:
            raise LogError(f"The log has more than {MAX_LOG_READINGS * 20} records. Split the flight into parts.")
        has_xy = record.get("x_m") is not None and record.get("y_m") is not None
        has_ll = record.get("lat") is not None and record.get("lon") is not None
        if use_degrees is None:
            if not (has_xy or has_ll):
                raise LogError(f"Record {index + 1} has neither x_m and y_m nor lat and lon.")
            use_degrees = not has_xy
        if use_degrees:
            a, b = _number(record, "lon", index), _number(record, "lat", index)
            if not (-90 <= b <= 90 and -180 <= a <= 180):
                raise LogError(f"Record {index + 1} has lat {b} and lon {a}, outside the range of degrees.")
        else:
            a, b = _number(record, "x_m", index), _number(record, "y_m", index)
        t = _number(record, "t_s", index)
        z = _number(record, "z_m", index)
        ppm = _number(record, "ch4_ppm", index)
        ws = _number(record, "wind_speed_mps", index, required=False)
        wd = _number(record, "wind_from_deg", index, required=False)
        if ws is None:
            if wind_speed <= 0:
                raise LogError(f"Record {index + 1} has no wind_speed_mps. Add it, or give a wind speed for the whole log.")
            ws = wind_speed
        if wd is None:
            if wind_from_deg < 0:
                raise LogError(f"Record {index + 1} has no wind_from_deg. Add it, or give a wind direction for the whole log.")
            wd = wind_from_deg
        if not 0 <= z <= 500:
            raise LogError(f"Record {index + 1} has z_m = {z}, and the height above ground must lie between 0 and 500 m.")
        if ppm < 0 or ppm > 10_000:
            raise LogError(f"Record {index + 1} has ch4_ppm = {ppm}, outside 0 to 10,000 ppm.")
        if not 0.5 <= ws <= 30:
            raise LogError(f"Record {index + 1} has a wind speed of {ws} m/s. The plume model needs 0.5 to 30 m/s.")
        rows.append((t, a, b, z, ppm, ws, wd % 360.0))
    if len(rows) < 10:
        raise LogError(f"The log has {len(rows)} usable records, and the estimator needs at least 10.")
    data = np.array(rows)
    data = data[np.argsort(data[:, 0], kind="stable")]
    origin = None
    if use_degrees:
        lat0, lon0 = float(data[0, 2]), float(data[0, 1])
        origin = (lat0, lon0)
        data[:, 1] = np.radians(data[:, 1] - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
        data[:, 2] = np.radians(data[:, 2] - lat0) * EARTH_RADIUS_M
    # one-second means, as the estimator was tuned for; the wind is averaged as a vector
    second = np.floor(data[:, 0] - data[0, 0]).astype(int)
    _, start = np.unique(second, return_index=True)
    toward = met_from_to_math_toward(data[:, 6])
    u, v = data[:, 5] * np.cos(toward), data[:, 5] * np.sin(toward)
    mean = np.add.reduceat
    count = np.diff(np.append(start, len(second)))
    cols = [mean(data[:, k], start) / count for k in range(5)] + [mean(u, start) / count, mean(v, start) / count]
    t, x, y, z, ppm, um, vm = cols
    if t.size > MAX_LOG_READINGS:
        raise LogError(f"The log covers {t.size} seconds, more than {MAX_LOG_READINGS}. Split the flight into parts.")
    if background_ppm <= 0:
        background_ppm = float(np.percentile(ppm, 10))
    return FlightLog(t=t - t[0], x=x, y=y, z=z, ppm=ppm - background_ppm, wind_speed=np.hypot(um, vm),
                     wind_toward=np.arctan2(vm, um), background_ppm=background_ppm, origin=origin)


def log_of_mission(platform: str = "multirotor", strategy: str = "lawnmower", seed: int = 1025,
                   max_time: float = 0.0) -> tuple[list[dict], Scenario]:
    """A flight log in the format of ``read_log``, flown by the simulator, with the scenario that holds the truth."""
    check_choice("platform", platform, PLATFORMS)
    check_choice("strategy", strategy, SEARCHERS)
    scenario = sample_scenario(platform, int(seed))
    records: list[dict] = []
    background = MissionConfig().sensor.background_ppm

    def progress(t, pos, ppm, post, estimator) -> None:
        row = estimator.log.view()[-1]
        records.append({
            "t_s": round(float(t), 2), "x_m": round(float(pos[0]), 2), "y_m": round(float(pos[1]), 2),
            "z_m": round(float(pos[2]), 2), "ch4_ppm": round(background + float(ppm), 4),
            "wind_speed_mps": round(float(row[5]), 3),
            "wind_from_deg": round(float(math_toward_to_met_from(row[6])), 2),
        })

    run_mission(scenario, strategy, MissionConfig(max_time=float(max_time) or None), progress=progress)
    return records, scenario


def estimate_log(
    log: FlightLog,
    stability: str = "D",
    platform: str = "multirotor",
    site_margin: float = 50.0,
    q_min_kgph: float = 0.3,
    q_max_kgph: float = 500.0,
    n_particles: int = 4000,
    seed: int = 0,
    on_step: Callable[[Step], None] | None = None,
    stop: Callable[[], bool] | None = None,
) -> Outcome:
    """Run the source term estimator over a flight log and return the posterior.

    The prior on the leak position is uniform over the box around the flight path grown by ``site_margin``. ``platform`` picks the outlier scale of the likelihood and the stopping rule of that aircraft in the original, so ``converged`` says whether the posterior is as tight as a search would have required.
    """
    check_choice("stability", stability, STABILITY)
    check_choice("platform", platform, PLATFORMS)
    check_range("site_margin", site_margin, 0, 5000)
    check_range("q_min_kgph", q_min_kgph, 0.01, 10_000)
    check_range("q_max_kgph", q_max_kgph, q_min_kgph * 1.5, 100_000)
    check_range("n_particles", n_particles, 200, 20_000)
    prof = PROFILES[platform]
    prior = Prior(
        float(log.x.min() - site_margin), float(log.x.max() + site_margin),
        float(log.y.min() - site_margin), float(log.y.max() + site_margin),
        log10_q_min=math.log10(q_min_kgph), log10_q_max=math.log10(q_max_kgph),
    )
    estimator = SourceTermEstimator(prior, ForwardModel(stability), likelihood_for(prof), n_particles=int(n_particles),
                                    rng=np.random.default_rng(int(seed)))
    track: list[Step] = []
    held, t_converged = 0, None
    post = estimator.posterior()
    for i in range(len(log)):
        if stop is not None and stop():
            break
        pos = (float(log.x[i]), float(log.y[i]), float(log.z[i]))
        estimator.update(float(log.t[i]), pos, float(log.ppm[i]), float(log.wind_speed[i]), float(log.wind_toward[i]))
        post = estimator.posterior()
        held = held + 1 if post.position_spread < prof.pos_tol and post.log10_q_std < prof.log10_q_tol else 0
        if held >= 5 and t_converged is None:
            t_converged = float(log.t[i])
        lo, hi = post.q_kgph_ci90
        step = Step(float(log.t[i]), *pos, float(log.ppm[i]), float(post.mean[IX]), float(post.mean[IY]),
                    post.position_spread, post.q_kgph_median, lo, hi)
        track.append(step)
        if on_step is not None:
            on_step(step)
    particles = sample_particles(estimator, 400, seed=int(seed))
    extra: dict[str, Any] = {"background_ppm": round(log.background_ppm, 4), "stability": stability,
                             "platform": platform, "prior_box": [round(v, 1) for v in (prior.xmin, prior.xmax,
                                                                                         prior.ymin, prior.ymax)]}
    ll = log.to_latlon(float(post.mean[IX]), float(post.mean[IY]))
    if ll is not None:
        extra["est_lat"], extra["est_lon"] = round(ll[0], 7), round(ll[1], 7)
    return Outcome(
        converged=t_converged is not None, t_end=float(track[-1].t) if track else 0.0, est_x=float(post.mean[IX]),
        est_y=float(post.mean[IY]), est_h=float(np.median(particles[:, 2])), q_kgph=post.q_kgph_median,
        q_ci90=post.q_kgph_ci90, spread=post.position_spread, n_readings=len(track), t_converged=t_converged,
        particles=particles, track=track, extra=extra,
    )


class OnlineEstimator:
    """The estimator fed one raw reading at a time, as on board, with one-second averaging.

    ``box`` is (x min, x max, y min, y max) in metres, the area that holds the leak. ``background_ppm`` is subtracted from the readings. ``add`` returns a ``Step`` when a one-second window closes, and None otherwise.
    """

    def __init__(self, box: tuple[float, float, float, float], stability: str = "D", platform: str = "multirotor",
                 background_ppm: float = 1.95, q_min_kgph: float = 0.3, q_max_kgph: float = 500.0,
                 n_particles: int = 4000, seed: int = 0):
        check_choice("stability", stability, STABILITY)
        check_choice("platform", platform, PLATFORMS)
        x0, x1, y0, y1 = (float(v) for v in box)
        if not (x1 - x0 >= 1 and y1 - y0 >= 1):
            raise ValueError(f"The search box {box} is empty. Give x_max above x_min and y_max above y_min.")
        if (x1 - x0) * (y1 - y0) > 1e8:
            raise ValueError("The search box is larger than 10 km by 10 km. Narrow it to the site.")
        check_range("background_ppm", background_ppm, 0, 1000)
        check_range("q_min_kgph", q_min_kgph, 0.01, 10_000)
        check_range("q_max_kgph", q_max_kgph, q_min_kgph * 1.5, 100_000)
        check_range("n_particles", n_particles, 200, 20_000)
        self.prof = PROFILES[platform]
        self.background = float(background_ppm)
        prior = Prior(x0, x1, y0, y1, log10_q_min=math.log10(q_min_kgph), log10_q_max=math.log10(q_max_kgph))
        self.estimator = SourceTermEstimator(prior, ForwardModel(stability), likelihood_for(self.prof),
                                             n_particles=int(n_particles), rng=np.random.default_rng(int(seed)))
        self.window: list[tuple[float, ...]] = []
        self.window_second: int | None = None
        self.t0: float | None = None
        self.last_t = -math.inf
        self.track: list[Step] = []
        self.held = 0
        self.t_converged: float | None = None
        self.seed = int(seed)

    def add(self, t: float, x: float, y: float, z: float, ch4_ppm: float, wind_speed: float,
            wind_from_deg: float) -> Step | None:
        values = (t, x, y, z, ch4_ppm, wind_speed, wind_from_deg)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f"The reading {values} holds a value that is not a finite number.")
        if t < self.last_t:
            raise ValueError(f"The reading at t = {t} s comes after one at t = {self.last_t} s. Send them in order.")
        if not 0.5 <= wind_speed <= 30:
            raise ValueError(f"The reading at t = {t} s has a wind speed of {wind_speed} m/s. The plume model needs 0.5 to 30 m/s.")
        self.last_t = t
        if self.t0 is None:
            self.t0 = t
        second = int(math.floor(t - self.t0))
        step = None
        if self.window_second is not None and second != self.window_second:
            step = self.flush()
        self.window_second = second
        toward = float(met_from_to_math_toward(wind_from_deg))
        self.window.append((t, x, y, z, ch4_ppm - self.background, wind_speed * math.cos(toward),
                            wind_speed * math.sin(toward)))
        return step

    def flush(self) -> Step | None:
        """Assimilate the open window, if any, and return the step."""
        if not self.window:
            return None
        w = np.array(self.window)
        self.window = []
        t, x, y, z, ppm, u, v = w.mean(axis=0)
        t = float(t - self.t0)
        pos = (float(x), float(y), float(z))
        self.estimator.update(t, pos, float(ppm), float(math.hypot(u, v)), float(math.atan2(v, u)))
        post = self.estimator.posterior()
        ok = post.position_spread < self.prof.pos_tol and post.log10_q_std < self.prof.log10_q_tol
        self.held = self.held + 1 if ok else 0
        if self.held >= 5 and self.t_converged is None:
            self.t_converged = t
        lo, hi = post.q_kgph_ci90
        step = Step(t, *pos, float(ppm), float(post.mean[IX]), float(post.mean[IY]), post.position_spread,
                    post.q_kgph_median, lo, hi)
        self.track.append(step)
        return step

    def outcome(self) -> Outcome:
        post = self.estimator.posterior()
        particles = sample_particles(self.estimator, 400, seed=self.seed)
        return Outcome(
            converged=self.t_converged is not None, t_end=self.track[-1].t if self.track else 0.0,
            est_x=float(post.mean[IX]), est_y=float(post.mean[IY]), est_h=float(np.median(particles[:, 2])),
            q_kgph=post.q_kgph_median, q_ci90=post.q_kgph_ci90, spread=post.position_spread,
            n_readings=len(self.track), t_converged=self.t_converged, particles=particles, track=self.track,
            extra={"background_ppm": self.background},
        )


def score(outcome: Outcome, scenario: Scenario) -> Outcome:
    """Fill in the truth of a simulated scenario, for a log made by ``log_of_mission``."""
    s = scenario.source
    err = math.hypot(outcome.est_x - s.x, outcome.est_y - s.y)
    return replace(outcome, true_x=s.x, true_y=s.y, true_q_kgph=s.q_kgph, pos_error=err,
                   success=outcome.converged and err <= scenario.profile.success_radius)


# ---------------------------------------------------------------- benchmark
@dataclass
class Summary:
    """Statistics of one strategy over a set of scenarios, defined as in the original."""

    strategy: str
    n: int
    localised: float
    ci_lo: float
    ci_hi: float
    confidently_wrong: float
    t_median: float
    err_median: float
    q_factor_median: float
    q_ci_cover: float
    flight_km: float


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval of a share k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarise(strategy: str, outcomes: list[Outcome]) -> Summary:
    """Localised means that the search stopped by its own test and the leak lies within the success radius."""
    n = len(outcomes)
    ok = [o for o in outcomes if o.success]
    wrong = [o for o in outcomes if o.converged and not o.success]
    lo, hi = wilson(len(ok), n)

    def med(values: list[float]) -> float:
        return float(np.median(values)) if values else float("nan")

    if strategy == "mass_balance":
        errs = [abs(math.log10(o.extra["mass_balance_q_kgph"] / o.true_q_kgph)) for o in outcomes
                if o.extra.get("mass_balance_q_kgph", 0) > 0]
    else:
        errs = [abs(math.log10(o.q_kgph / o.true_q_kgph)) for o in ok]
    cover = [o.q_ci90[0] <= o.true_q_kgph <= o.q_ci90[1] for o in ok]
    return Summary(
        strategy=strategy, n=n, localised=len(ok) / n if n else float("nan"), ci_lo=lo, ci_hi=hi,
        confidently_wrong=len(wrong) / n if n else float("nan"), t_median=med([o.t_converged for o in ok]),
        err_median=med([o.pos_error for o in ok]), q_factor_median=10 ** med(errs) if errs else float("nan"),
        q_ci_cover=float(np.mean(cover)) if cover else float("nan"), flight_km=med([o.flight_km for o in outcomes]),
    )


def benchmark(platform: str, strategies: Iterable[str], seeds: Iterable[int], run_seed: int = 0,
              n_particles: int = 4000) -> Iterator[tuple[str, Outcome | Summary]]:
    """Fly the strategies over the scenarios and yield ``("mission", outcome)`` items and, per strategy, a ``("summary", summary)``."""
    seeds = list(seeds)
    for strategy in strategies:
        outcomes = []
        for seed in seeds:
            o = simulate(platform, strategy, seed, run_seed=run_seed, n_particles=n_particles)
            o.track, o.particles = [], np.zeros((0, 5))
            outcomes.append(o)
            yield "mission", o
        yield "summary", summarise(strategy, outcomes)


# ---------------------------------------------------------------- picture
def mission_picture(outcome: Outcome, title: str = "") -> str:
    """A map of the flight, the readings, the posterior samples, the estimate and the truth, as a PNG data URI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=110)
    try:
        if outcome.track:
            x = np.array([s.x for s in outcome.track])
            y = np.array([s.y for s in outcome.track])
            ppm = np.array([max(s.ppm, 0.0) for s in outcome.track])
            ax.plot(x, y, color="#9a9a9a", lw=0.8, zorder=1)
            sc = ax.scatter(x, y, c=ppm, s=8 + 40 * (ppm / (ppm.max() or 1.0)), cmap="Oranges", zorder=2,
                            vmin=0, vmax=max(float(np.percentile(ppm, 99)), 0.05))
            fig.colorbar(sc, ax=ax, shrink=0.8, label="CH₄ enhancement (ppm)")
            ax.plot(x[0], y[0], marker="^", color="#191919", ms=7, ls="none", label="start", zorder=4)
        if outcome.particles.size:
            ax.scatter(outcome.particles[:, IX], outcome.particles[:, IY], s=3, color="#257de0", alpha=0.35,
                       zorder=3, label="posterior samples")
        ax.plot(outcome.est_x, outcome.est_y, marker="o", mfc="white", mec="#257de0", mew=2, ms=9, ls="none",
                label="estimate", zorder=5)
        if outcome.true_x is not None:
            ax.plot(outcome.true_x, outcome.true_y, marker="*", color="#d62728", ms=14, ls="none", label="true leak",
                    zorder=6)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("east (m)")
        ax.set_ylabel("north (m)")
        ax.legend(loc="best", fontsize=7, frameon=False)
        ax.set_title(title, fontsize=9, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format="png")
    finally:
        plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


__all__ = [
    "HELD_OUT_SEEDS", "LOG_FIELDS", "OnlineEstimator", "PLATFORMS", "SEARCHERS", "STABILITY", "STRATEGIES", "FlightLog", "LogError",
    "Outcome", "Step", "Summary", "benchmark", "estimate_log", "log_of_mission", "mission_picture", "read_log",
    "sample_particles", "score", "simulate", "summarise", "wilson", "IQ",
]
