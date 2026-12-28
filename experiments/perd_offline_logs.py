"""Held-out check of the flight-log operation of the PERD workflow.

The simulator flies a lawnmower survey or an infotaxis search over the held-out scenarios (seeds 1000 to 1049). The estimator then reads the flight log afresh, as ``estimate_log`` does for a log that a person brings. The naive benchmark places the leak at the strongest one-second reading.

    python experiments/perd_offline_logs.py --strategy lawnmower --seeds 1000:1050
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import leak_finder as lf  # noqa: E402


def one(platform: str, strategy: str, seed: int) -> dict:
    records, scenario = lf.log_of_mission(platform, strategy, seed)
    log = lf.read_log(records)
    out = lf.score(lf.estimate_log(log, stability=scenario.stability, platform=platform, seed=seed), scenario)
    k = int(np.argmax(log.ppm))
    naive = math.hypot(log.x[k] - scenario.source.x, log.y[k] - scenario.source.y)
    return {"seed": seed, "error_m": out.pos_error, "naive_error_m": naive, "converged": out.converged,
            "q_factor": 10 ** abs(math.log10(out.q_kgph / scenario.source.q_kgph)),
            "q_in_ci90": out.q_ci90[0] <= scenario.source.q_kgph <= out.q_ci90[1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="multirotor")
    ap.add_argument("--strategy", default="lawnmower")
    ap.add_argument("--seeds", default="1000:1050")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    a, b = (int(v) for v in args.seeds.split(":"))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, [args.platform] * (b - a), [args.strategy] * (b - a), range(a, b)))
    radius = lf.PROFILES[args.platform].success_radius
    err = np.array([r["error_m"] for r in rows])
    naive = np.array([r["naive_error_m"] for r in rows])
    print(json.dumps({
        "platform": args.platform, "strategy": args.strategy, "n": len(rows),
        "median_error_m": round(float(np.median(err)), 2), "naive_median_error_m": round(float(np.median(naive)), 2),
        "within_radius": round(float(np.mean(err <= radius)), 3),
        "naive_within_radius": round(float(np.mean(naive <= radius)), 3),
        "estimator_closer": round(float(np.mean(err < naive)), 3),
        "median_q_factor": round(float(np.median([r["q_factor"] for r in rows])), 3),
        "q_in_ci90": round(float(np.mean([r["q_in_ci90"] for r in rows])), 3),
    }, indent=1))


if __name__ == "__main__":
    main()
