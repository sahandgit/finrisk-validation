# Measured execution

Real-data command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m finrisk.cli run --data real --out example_output`. Completed successfully; fixed seed 42. Source checksums are in `example_output/summary.json`. Tests: `python -m pytest -q`: 11 passed (5.53 seconds on the development environment). Raw datasets and generated SQLite/CSV are intentionally excluded from the distributable repository; recreate these with the command above.

Development environment: Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, Matplotlib 3.10.8. Dependencies are declared in pyproject.toml; minor numerical variation between BLAS/optimizer versions is possible. Docker and remote CI configuration provided, not claimed to have been run.
