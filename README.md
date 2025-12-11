# Ride Assignment Optimizer

Optimize 10 passenger rides with 7 drivers (max 2 rides/driver) in Tehran, minimizing total distance. Generates interactive maps and (for savings algorithm) a convergence plot.

## Features
- Algorithms: `greedy` (default), `savings` (Clarke-Wright–inspired), `genetic`.
- Constraints: each driver used, ≤2 passengers/driver, pickup order respected (first picked is first dropped in double-ride).
- Outputs:
  - `initial_passenger_driver_locations.html` (drivers + pickups/dropoffs, color-labeled drivers).
  - `ride_assignment_map.html` (routes with directed dotted lines, all drivers shown).
  - For `savings`: `savings_progress_YYYYMMDD_HHMMSS.png` (distance over iterations).
- Logging: total distance, vehicles used, computation time, duplicate origin check.

## Setup
```bash
pip install -e .
```

## Run
```bash
# Greedy (default, lowest distance among current heuristics)
python -m ride_assignment --input DataScientist-Task-Final.xlsx --algorithm greedy

# Clarke-Wright–inspired savings (also saves PNG plot)
python -m ride_assignment --input DataScientist-Task-Final.xlsx --algorithm savings

# Genetic algorithm
python -m ride_assignment --input DataScientist-Task-Final.xlsx --algorithm genetic
```

Common options:
- `--output-map ride_assignment_map.html` (assignment map)
- `--initial-map initial_passenger_driver_locations.html`
- `--no-visual` (skip assignment map)
- `--no-initial-visual` (skip initial map)
- `--sheet <index>` (Excel sheet)
- `--log-level {DEBUG,INFO,...}` and `--log-file run.log`

## Current results (with provided data)
- Greedy: ~222 km, 7 drivers, ~0.6 s
- Savings: ~238 km, 7 drivers, ~0.3 s (+ PNG plot)
- Genetic: ~232 km, 7 drivers, ~28 s

## Notes on algorithms
- All include driver-to-pickup distance in cost.
- Savings progress is plotted per run (PNG timestamped).
- Genetic uses tournament selection, crossover with repair, mutation with swaps/reassign; penalties for >2 rides/driver or unused drivers.

## Files of interest
- `ride_assignment/solver.py` — algorithms, visualization, plotting
- `ride_assignment/__main__.py` — CLI entrypoint
- `ride_assignment_solver.py` — compatibility runner
- `DataScientist-Task-Final.xlsx` — input data


