# PlumeNav Leak Finder

A drone with a methane analyser and an anemometer looks for a leak at an oil and gas site and measures its emission rate. This workflow runs **PlumeNav**, a method by Murad, on PERD. A particle filter weighs hypotheses of the leak's position, release height and rate and of the error of the measured wind direction. An information-seeking planner (infotaxis) chooses where the drone flies next and stops the search once the estimate is tight.

The original repository is [muradhub/plumenav](https://github.com/muradhub/plumenav), under the MIT licence. Its README is kept in [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md), and the method is written up in [`docs/method.md`](docs/method.md). All credit for the method, the simulator and the benchmark goes to its author.

## Operations

| Operation | Mode | Purpose |
| --- | --- | --- |
| `simulate_mission` | output stream | Flies one simulated mission of a multirotor or a fixed-wing drone and streams the estimate after each one-second reading, then a result and a map |
| `estimate_flight_log` | output stream | Runs the estimator over a flight log from PERD's file manager, or over a simulated example log, without the planner |
| `run_benchmark` | output stream | Flies search strategies over seeded scenarios and summarises the share of leaks localised, as the original does |
| `estimate_readings` | input stream | Takes a stream of readings and returns the estimate as JSON text |
| `live_estimate` | bidirectional | Answers a stream of raw readings with the estimate after each second, as on board a drone |
| `scenario_info` | unary | Describes the leak, the weather and the launch point of a simulated scenario |

The search strategies are infotaxis, Entrotaxis, cast and surge, a lawnmower survey and a mass balance curtain. The two platforms of the original are a multirotor over a 300 m site with leaks of 1 to 30 kg/h and a 15 min battery, and a fixed-wing over a 1 km block with leaks of 30 to 400 kg/h and a 30 min budget.

The method lives in the package `plumenav/` and in `leak_finder.py`, which work without PERD. The page is `page.py`.

## Results

The original evaluates its strategies on 50 scenarios per platform drawn from seeds 1000 to 1049, which were not used during development. Its parameters were tuned on seeds 1 to 16, so these scores are held out. A mission counts as localised when the search stops by its own confidence test with the leak within 10 m (multirotor) or 40 m (fixed-wing).

| Measure | Published | Reproduced here |
| --- | --- | --- |
| Multirotor, infotaxis, localised | 94 % (95 % interval 84 to 98 %) | 94 %, all 50 missions identical |
| Multirotor, infotaxis, median time and error | 169 s, 2.8 m | 169 s, 2.8 m |
| Multirotor, infotaxis, median rate error factor | 1.15 | 1.15 |
| Fixed-wing, infotaxis, localised | 86 % | 86 %, all 50 missions identical |
| Example mission, seed 1025 | 2.1 m, 13.7 kg/h (11.0 to 16.7) against 18.5 kg/h | the same |

The simplest searches serve as the benchmark, on the same held-out scenarios and the same plumes.

| Multirotor strategy | Localised | Rate error factor |
| --- | --- | --- |
| Infotaxis | 94 % | 1.15 |
| Entrotaxis | 40 % | 1.11 |
| Cast and surge | 30 % | 1.16 |
| Lawnmower survey | 0 % | none localised |
| Mass balance curtain | rate only | 1.31 |

On the fixed-wing, Entrotaxis (90 %) and infotaxis (86 %) tie, and the lawnmower survey localises 16 %.

With three other seeds of the particles and the planner (the option `run_seed`), the multirotor infotaxis search localised 96 %, 94 % and 94 % of the 50 held-out leaks, with median errors of 3.0 to 3.2 m. The coverage of the 90 % interval of the rate ranged from 72 % to 85 %.

The flight-log operation was checked on the same 50 scenarios with lawnmower survey logs, read afresh by the estimator. It placed the leak a median 13.8 m from the truth and within 10 m in 32 % of the logs. The simple benchmark, the position of the strongest reading, was a median 54.7 m off and never within 10 m. `experiments/perd_offline_logs.py` repeats this check.

**Weaknesses.** In 6 % (multirotor) and 12 % (fixed-wing) of searches infotaxis stops confidently in the wrong place. On the multirotor the 90 % interval of the rate covers the truth in only 72 % of localised missions, so the intervals are too narrow. All results come from a simulator. The method has not been tested on field data.

## The user's own data

`estimate_flight_log` reads a JSON file of the type `json` from PERD's file manager. The file is a list of records, one per reading.

| Field | Unit | Required |
| --- | --- | --- |
| `t_s` | s | yes |
| `x_m`, `y_m` | m east and north of any local origin | either these |
| `lat`, `lon` | degrees | or these |
| `z_m` | m above ground | yes |
| `ch4_ppm` | ppm, the absolute methane concentration | yes |
| `wind_speed_mps` | m/s | if known |
| `wind_from_deg` | degrees clockwise from north that the wind blows from | if known |

An example record is `{"t_s": 12.0, "x_m": -84.2, "y_m": 31.5, "z_m": 5.0, "ch4_ppm": 2.41, "wind_speed_mps": 3.2, "wind_from_deg": 250}`. Readings are averaged to one second, as the estimator was tuned for. The background is the 10th percentile of the readings unless the page names one, and a wind for the whole flight stands in for records without wind. The page also asks for the Pasquill stability class and the margin of the search area around the flight. A record with a missing or wrong value stops the run with a message that names the record. `tools/to_json.py` makes such a file from a CSV table with these columns.

Without a file, the page flies a simulated lawnmower survey or search and estimates from its log, with the truth known.

## Data

The data are synthetic and come from the code of the repository, a Lagrangian puff simulator with a meandering wind. No external data are included.

## Run locally

```bash
pip install -r requirements.txt perd-worker
python -m pytest -q tests
plumenav run --platform multirotor --strategy infotaxis --seed 1025
```

`bash experiments/reproduce.sh` repeats every number of the original README in about an hour on eight threads. On this workflow's machine a mission takes 4 to 9 s.

## Licence

MIT, as the original. The copyright line of the original, "Copyright (c) 2026 Murad", is kept in `LICENSE`. `user_files.py` and `tools/to_json.py` come from the PERD workflow [Mechtanium/perd-drillopt-mse](https://github.com/Mechtanium/perd-drillopt-mse), also under the MIT licence.
