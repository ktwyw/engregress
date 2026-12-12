# Changelog

## 1.0.0 — 2026-12-12

First audited public textbook and pure-NumPy package release (*Regression Analysis from Scratch in Python*).

- **Core Pure-NumPy Library (`src/engregress/`, 18 modules, `numpy>=1.24` only)**:
  - Unified QR whitened solver (`linear._fit_whitened`) delivering exact centered weighted/GLS $R^2$, degrees of freedom, and Gaussian weight/Cholesky log-likelihood Jacobians across `linear.wls`, `errors.gls`, and `errors.cochrane_orcutt(..., prais_winsten=True)`.
  - Scale-invariant heteroscedastic out-of-sample prediction intervals (`linear.predict(..., weights=...)`, `nonlinear.predict(..., weights=...)`), Stieltjes three-term recurrence out-of-sample orthogonal polynomials (`linear.polynomial(..., orthogonal=True, return_basis=True)`), and gap-aware AR(1) covariance and Cochrane–Orcutt (`times=...`).
  - Leverage-one ( $h_{ii} = 1$ ) guards across diagnostics, sandwich covariances, and wild/residual bootstraps; intercept-aware VIF and Breusch–Pagan tests; exact $n - p$ H1 covariance in `robust.m_estimate`; and scale-equivariant Hunter–Lange (2000) continuation MM quantile regression (`robust.quantile`) and variance-scaled coordinate descent (`regularized.elastic_net`).
  - Exact float64 digamma/trigamma Negative Binomial $\theta$ score/information and exact Gamma MLE log-likelihood (`glm`), root-bisected profile-likelihood intervals (`nonlinear.profile_ci`), cancellation-free conjugate Normal-Inverse-Gamma Bayesian linear regression (`multivariate.bayesian_linear`), and lazy-loaded `josey2024` publication styling (`engregress.plotting`).
- **40-Notebook Open Textbook & Jupyter Book 2 Website (`https://ktwyw.github.io/engregress/`)**:
  - 20 executed chapters (`notebooks/00..19_*.ipynb`) and 20 worked-solution notebooks (`solutions/00..19_solutions.ipynb`) built deterministically from percent-format sources (`lessons/` and `solution_lessons/`) with 200-dpi `josey2024` publication figures in every chapter and solution.
  - Complete mathematical notation guide (`docs/notation.md`), LaTeX-typeset theory notes (`docs/THEORY.md`), primary-source bibliography (`docs/references.md`), and dual `MIT` / `CC BY 4.0` licensing (`DATA_LICENSE.md`).
- **Stratified Verification & Hardened CI**:
  - **209 / 209** stratified checks in `docs/VALIDATION.md` (`Tier 1`: exact analytical identities and NIST StRD certified benchmarks; `Tier 2`: `statsmodels`, `scikit-learn`, and `SciPy` reference solvers; `Tier 3`: Monte Carlo coverage, power, and fault-injected engineering datasets), verified alongside pure-NumPy minimal-wheel tests, multi-OS Python 3.10–3.13 unit/hygiene tests, and 5-shard fresh-kernel notebook execution.

## 0.1.0 — 2026-10-03

Initial private pre-audit draft of the `engregress` library, course datasets, and 20-chapter notebook suite.
