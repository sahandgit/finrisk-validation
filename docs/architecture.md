# Architecture and validation

```
Publisher originals or seeded fixtures --> data.py + checksums
                              |
                              +--> credit.py --> held-out metrics & stress
                              +--> market.py --> rolling dated forecasts
                                               |
                      CLI orchestration --> report.py --> static HTML/PNG/CSV
                                               |
                                               +--> store.py --> SQLite run registry
                                                                  |
                                                                  +--> read-only FastAPI
```

Schema: runs primary key run_id; forecast primary key (run_id,date,model), ordered dates, numeric values and exception flag. Run insert/replacement transactional. SQL types/constraints are conventional and portable to PostgreSQL with parameter/style and driver modifications; this release implements SQLite only. No cloud deployment, login, or role-based access control; bind to localhost. API has no write endpoints.

Unit tests: analytical ECL cases/limits, split disjointness, duplicate quantile bins, adverse-stress monotonicity/reproducibility, actual model fitting, exact fractional empirical tail, exception coverage edge cases, stationary GARCH and no-lookahead mutation. End-to-end: CLI from fixture to plots, HTML/CSV/JSON/database and API route status. CI on Python 3.11 and 3.12, Docker recipe included; local execution tested, hosted CI and Docker runtime not verified here. To rerun: `python -m pytest -q`.

Validation checks: separate train/cal/reference/test; no data imputation or leakage from test fitting; test input finite, binary target; unique ordered FX index, positive observed rates; check original file hashes; deterministic seeds; no synthetic fallback for real data. Report all metrics and adverse findings.
