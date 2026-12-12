# Contributing

Contributions to `engregress` are welcome — bug reports, additional validation benchmarks, clarity improvements, and exercise extensions.

- **Bug reports**: Open a GitHub issue with a minimal reproducible script (fixed `np.random.default_rng` seed, inputs, expected result, and actual output).
- **New estimators or diagnostics**: Keep runtime dependencies strictly limited to **NumPy** (`dependencies = ["numpy>=1.24"]`). Include a docstring naming the mathematical formulation and primary reference, atomic unit tests in `tests/`, and at least one stratified verification check in `docs/validate.py` against an exact analytical identity or an external reference solver (`statsmodels`, `scikit-learn`, or `SciPy`).
- **Notebooks and worked solutions**: Edit the canonical percent-format sources in `lessons/00_*.py .. 19_*.py` and `solution_lessons/00_solutions.py .. 19_solutions.py`, then rebuild and execute in fresh single-threaded kernels via:
  - `python tools/build_notebooks.py`
  - `python tools/check_notebooks.py --execute`
  - `python tools/build_notebooks.py --check`
  Never hand-edit `.ipynb` JSON directly; CI enforces exact source-to-notebook synchronization.
- **Bundled course datasets**: Generated deterministically by `tools/make_course_data.py` (`seed = 2026`); modify the generator rather than editing CSV files by hand.
- **Pre-submission check**: Run `ruff check .`, `pytest -q`, `python docs/validate.py --strict`, and `python tools/build_notebooks.py --check`.
