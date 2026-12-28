# Changelog

## 0.1.0

- First version as a PERD workflow, made from PlumeNav by Murad at commit 1302a4d.
- Six operations: `simulate_mission`, `estimate_flight_log`, `run_benchmark`, `estimate_readings`, `live_estimate` and `scenario_info`, with a page and three result layouts.
- The estimator reads flight logs from PERD's file manager, in local metres or in degrees, and the page offers simulated example logs.
- `run_mission` takes an optional progress callback, and `MissionConfig` an optional `run_seed` for other particle and planner draws. The defaults give the published results unchanged.
- The original README moved to `docs/UPSTREAM_README.md`.
