# BlackPy: conventions for Claude Code sessions

BlackPy takes a black hole metric, computes its standard observables, and
constrains its parameters with observational data (QPOs, EHT shadow size).
Read `DESIGN_NOTES.md` for the reasoning behind the decisions listed here.

## Fixed decisions (do not change without the owner's approval)

| Item | Decision |
|---|---|
| Project / repo name | BlackPy |
| PyPI distribution name | `blackpy-gr` (`blackpy` is taken) |
| Import name | `import blackpy` |
| License | MIT, `Copyright (c) 2026 Pahlavon Yovqochev` |
| Python | 3.10+ |
| Numerical core | JAX with `jax_enable_x64 = True` always (`jit`, `vmap`, autodiff) |
| Symbolic layer | sympy, only for metric input and geometry checks |
| Derivatives | Automatic differentiation only. **No finite differences** in the numerical core |
| Samplers | `sampler="emcee"` or `sampler="dynesty"`; both must work |
| Dependencies | numpy, scipy, matplotlib, corner, pyyaml, emcee, dynesty, jax, sympy. Anything else must be justified in `DESIGN_NOTES.md` |
| Tooling | pyproject.toml (hatchling), pytest, ruff, GitHub Actions CI, MkDocs |
| Language | English everywhere (code, comments, docs, commits) |
| Version | 1.0.0rc1 (single source: `src/blackpy/_version.py`); the owner sets 1.0.0 |

## Design principle: "symbolic in, numeric core"

Two metric classes (both subclasses of `blackpy.metric.Metric`):

- `StaticSpherical`: `ds^2 = -f dt^2 + dr^2/g + h dOmega^2`;
- `StationaryAxisymmetric` (since v0.2):
  `ds^2 = g_tt dt^2 + 2 g_tphi dt dphi + g_phiphi dphi^2 + g_rr dr^2 + g_thth dtheta^2`
  with components functions of `(r, theta)`.

A metric is defined either

1. symbolically (`from_sympy`): sympy runs the geometry checks, then the
   expressions are converted once with `sympy.lambdify(..., modules="jax")`; or
2. numerically (callables): any JAX-traceable callable, including
   interpolants of numerical solutions (`blackpy.metric.interpolated.spline`).
   Symbolic checks are skipped with a clear message; numerical (autodiff)
   versions are used instead.

Every observable is computed numerically by one shared toolbox
(`blackpy/_numerics.py`): forward-mode autodiff derivatives, scan +
safeguarded-Newton root finding, Gauss-Legendre quadrature.

## Code structure rules

- Each observable has a pure, JAX-traceable **core function**
  `xxx_core(metric, p, *scalar_args, **static_options)` where `p` is the 1-D
  parameter array, and a thin **public wrapper** that calls
  `metric.evaluate(core, params, *args, **options)`. `evaluate` handles
  keyword parameters, broadcasting, `vmap`, `jit` and caching. New
  observables must follow this pattern; likelihoods call core functions.
- Root-finding outputs have fixed length (NaN padded) so they stay
  `jit`/`vmap`-compatible. "Not found" is NaN in vectorised functions and an
  explicit result object or message in scalar "list everything" functions.
  A horizonless configuration is a result, not an error.
- **Static and rotating paths.** Core functions dispatch on
  `metric.is_rotating_class`: rotating metrics go to the general formulas in
  `orbits/axisymmetric.py`, `light/rotating.py`, `geometry/axisymmetric.py`;
  static metrics keep their specialised v0.1 formulas, which must not change.
  `StaticSpherical.as_axisymmetric()` sends a static metric through the
  general path; every general formula must be tested against the static one
  this way. Orbit cores take `direction` (+1 prograde, -1 retrograde) as a
  static option; public functions take `direction="prograde" | "retrograde"`.
- A rotating metric must be reflection symmetric for equatorial orbits
  (`require_equatorial_orbits`) and have separable null geodesics for the
  shadow (`require_separable`). Refuse clearly otherwise; never return a
  number that silently assumes the property.
- Generated or deformed rotating metrics (`rotating_from_static`, Johannsen)
  are models: docstrings must say that the source has to be checked with
  `blackpy.geometry.effective_source`, never assumed.
- `CATALOGUE` holds the static metrics (v0.1 API, do not add rotating
  entries to it); rotating entries go to `ROTATING_CATALOGUE`.
- No global state apart from the x64 flag set in `blackpy/__init__.py`.
  Compiled-function caches live on the metric instance.
- Units: G = c = 1, lengths in units of M (Schwarzschild is `f = 1 - 2/r`).
  The physical mass enters only through `blackpy.constants.omega_to_hz`.
- Conventions: signature (-,+,+,+); `G^mu_nu = 8 pi T^mu_nu`;
  `rho = -T^t_t`, `p_r = T^r_r`, `p_t = T^theta_theta`.
- **Event horizon = outermost black hole horizon, not the cosmological
  horizon.** In code: the outermost root of `g` with `g' > 0` (or an extremal
  double root), **not** simply the outermost root: in de Sitter-like metrics
  the outermost root is the cosmological horizon. Use this wording in code,
  docstrings and docs.
- For rotating metrics the horizon functions use `g^rr` and the lapse
  squared; the surface `g^rr = 0` is the event horizon only if it does not
  depend on theta, and the code must report whether it does.
- Out-of-scope features (QNMs and thermodynamics, which are not scheduled
  because no data would use them; S2 orbits; non-separable ray tracing, and
  with it lensing by rotating metrics and continuum-fitting / iron-line
  likelihoods) are stubs that raise `NotImplementedError` or refuse with a
  message. Do not implement them silently or half-way. Nodal precession
  stays refused for `StaticSpherical` metrics (it vanishes identically).
- Plasma shadows of rotating metrics exist only for the separable class of
  Perlick & Tsupko (2017); other plasma distributions are refused, never
  approximated. Lensing and thin-disk results are predictions: they must
  not enter a likelihood without data and, for disks, ray tracing.

## Coding standards

- Type hints on public functions; NumPy-style docstrings with units and
  literature references.
- Small pure functions in the numerical core; clarity over cleverness.
- Error messages must tell the user what to do next.
- Every formula must have a source or a derivation in `docs/theory.md`, and
  a test in at least one known limit. Never invent formulas or citations; if
  a reference could not be checked, say so in the current report in `verification/`.
- Every catalogue metric is one file with its reference and at least one test.
- `ruff check` and `ruff format --check` must pass (line length 100).

## Public API and documentation (since 1.0)

- **Public API** = the names in `__all__` of `blackpy`, its sub-packages and
  public modules, plus `blackpy.errors`; everything else is private.
  `tests/test_public_api.py` snapshots it. Semantic versioning: a public name
  is removed or changes behaviour only in a major release, after at least one
  minor release with a `DeprecationWarning` that names the replacement
  (`blackpy._deprecation`). Adding names is allowed: update `__all__`, the
  snapshot, `docs/api.md` and the user guide.
- **Angles**: every angle in the public API is in radians; a quantity in
  degrees has `_deg` in its name (the fit parameter `inclination_deg`).
- **User-guide snippets are tested** (`tests/test_docs.py`): every Python block
  of `docs/user_guide.md`, `docs/quickstart.md`, `docs/data.md` and `README.md`
  runs, and its printed output must match the page. After a deliberate change,
  regenerate with `scripts/update_doc_outputs.py` and `docs/make_figures.py`
  and review the diff. Never weaken an integrity guard to quieten a snippet.
- User-facing messages point to the public documentation (`blackpy._links`),
  never to repository files (`DESIGN_NOTES.md`, `verification/`), which a
  `pip install` does not contain.
- Verification reports live in `verification/` (`v1.0.md` is the current one).

## Data-integrity rules (registry under `src/blackpy/data/registry/`)

- **Never write a number from memory.** A value may enter a YAML file only
  if it was read from the original paper text that was actually accessed in
  that session; record the exact location (table/figure/section) and how it
  was accessed in the `location` / `source_access` fields.
- If the original source cannot be accessed, the value stays `null`, a
  `TODO` entry is added to the file, and it is listed in the current report in `verification/`.
- A value taken from a secondary source must be labelled as such
  (`source_access`) and is not "verified".
- Every dataset carries `verified_by_human: false` until the project owner
  has checked it against the paper and flipped the flag by hand. Claude must
  never set it to `true`.
- Mass priors must record whether they are independent of the data they are
  combined with (`independent: true/false`): of QPO modelling for a QPO
  source, of the horizon-scale image for a shadow source. Using a
  non-independent mass prior triggers a `CircularInferenceWarning`; do not
  silence it.
- A quantity printed with different values in the same paper keeps all of
  them (`other_values`, each with its location) and says which is preferred
  and why (`preferred_reason`). Unresolved questions go to `open_questions`.
- Tests must not depend on unverified registry numbers (only on schema and
  loading). Reproductions of published constraints go to `examples/`.
- Published spins and fit results (`spin`, `published_fit`) are stored for
  comparison and to mark a source as rotating. They come from QPO fits in the
  Kerr metric (`independent: false`) and must never be used as priors
  automatically.

## Inference integrity guards (warnings, never silenced by default)

- circular mass priors (`CircularInferenceWarning`);
- posterior indistinguishable from prior (`PriorDominatedWarning`): do not
  call such a result a "constraint";
- unconverged chains (`ConvergenceWarning`);
- Savage-Dickey ratio evaluated at a prior boundary (boundary-reflected KDE,
  with a warning);
- a static metric fitted to a source with a published spin or a nodal QPO
  (`SpinIgnoredWarning`);
- spin strongly degenerate with another metric parameter
  (`DegeneracyWarning`; the posterior correlation is always recorded in
  `diagnostics["spin_correlations"]`); the same for plasma parameters
  (`diagnostics["plasma_correlations"]`);
- a model that does not fit (`PoorFitWarning`: posterior predictive p-value
  below 0.05), also attached to a Bayes factor whose favoured model fails;
  with zero or negative degrees of freedom the goodness of fit is reported
  as undefined, never as a p-value;
- a circularity bound combined with a definition of Delta C other than the
  one it was derived for (`CircularityDefinitionWarning`); every use of
  Delta C names its definition explicitly;
- a shadow bound resting on a mass that is not independent of the image
  (`CircularInferenceWarning`);
- joint fits of several shadow sources refuse to run until every sampled
  metric parameter is declared `shared` or `per_source`;
- a sampled spin shared by several black holes only by default, or a
  low-frequency QPO fitted as nodal precession with a QPO model outside the
  relativistic precession family without an explicit `use_low_frequency`
  (`ModelAssumptionWarning`);
- Fisher forecasts near a prior boundary (`ForecastWarning`) or for
  prior-dominated parameters (`PriorDominatedWarning`).

## Commands (macOS / Linux; on Windows use `.venv\Scripts\` instead of `.venv/bin/`)

```bash
python3 -m venv .venv                      # once
.venv/bin/python -m pip install -e ".[dev,docs]"
.venv/bin/python -m pytest -n 4 --dist loadfile                  # full suite (slow tests included)
.venv/bin/python -m pytest -m "not slow" -n 4 --dist loadfile    # quick subset
.venv/bin/python -m pytest -m "not slow"                         # without pytest-xdist
.venv/bin/ruff check src tests examples && .venv/bin/ruff format --check src tests examples
.venv/bin/python -m mkdocs build --strict  # documentation
.venv/bin/python -m build && .venv/bin/twine check dist/*         # sdist and wheel
.venv/bin/python scripts/update_doc_outputs.py docs/user_guide.md # refresh doc outputs
.venv/bin/python docs/make_figures.py                            # refresh doc figures
```

## Workflow

- Read `DESIGN_NOTES.md` section 7 ("Status at 1.0") first: it records what is
  done and what is left; `TO_DO.md` is the owner's release checklist.
- Build bottom-up: constants, metric, geometry, orbits, light, data, infer, plot.
- Run the tests after each module; commit small, meaningful changes.
- Never report a test as passing without having run it.
- Do not push and do not create remotes; the owner does that.
