# Content, Figures, and Synthetic Course Data License (CC BY 4.0)

This repository uses a dual-license structure separating executable software from educational prose, figures, and bundled datasets:

1. **Software and Source Code (`src/engregress/`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`)**:
   Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

2. **Educational Text, Rendered Notebook Outputs, Figures, and Synthetic Course Datasets (`docs/`, `notebooks/*.ipynb`, `solutions/*.ipynb`, `src/engregress/data/*.csv`)**:
   © 2026 Yanwei Wang (School of Engineering, Nazarbayev University, Astana, Kazakhstan).
   Licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**:
   https://creativecommons.org/licenses/by/4.0/

   You are free to share (copy and redistribute the material in any medium or format) and adapt (remix, transform, and build upon the material for any purpose, even commercially), provided that appropriate credit is given to **Yanwei Wang**, a link to the license is provided, and any changes made are indicated.

## Provenance of Bundled Datasets and Third-Party Reference Benchmarks

- **Bundled engineering CSV datasets (`src/engregress/data/*.csv`)**: `concrete.csv`, `energy.csv`, `spectra.csv`, `enzyme.csv`, `defects.csv`, and `batches.csv` are synthetic datasets with documented measurement faults generated deterministically by `tools/make_course_data.py` (fixed seed `2026`). No proprietary or unpublished third-party experimental logs are redistributed.
- **Third-party classical and NIST StRD benchmarks (`engregress.models`)**: Classical published benchmark datasets embedded for solver verification remain under the terms of their original public-domain or published sources credited in [`docs/references.md`](docs/references.md) and are excluded from the author's CC BY 4.0 claim:
  - **NIST Statistical Reference Datasets (`models.norris`, `models.longley`)**: Certified linear regression benchmarks from the National Institute of Standards and Technology (public domain, US Government work) and Longley (1967).
  - **Anscombe's Quartet (`models.anscombe`)**: Four eleven-point diagnostic datasets from Anscombe (1973), *The American Statistician*, 27(1), 17–21.
  - **Portland Cement Heat-of-Hardening Data (`models.hald`)**: Thirteen four-component clinker heat measurements from Woods, Steinour, and Starke (1932), popularized by Hald (1952) and Draper and Smith (1998).
