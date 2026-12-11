# Review instructions for mkl_random

mkl_random is the oneMKL-backed version of legacy `numpy.random`. Users reach it through `MKLRandomState`,
through `mkl_random.interfaces.numpy_random`, and through runtime patching that installs it in place of
`numpy.random`. "Breaking" here means any of these: a wrong or uninitialized sample, a fixed-seed stream that
changes without a CHANGELOG note, a NumPy-incompatible signature, return type or accepted value, or a
build that fails for conda or wheels on Linux, Windows or macOS.

## Severity in this repository
- **Critical**: uninitialized or garbage output returned as random values (a parameter MKL rejects, an
  unchecked VSL status, an out-of-range `brng` index); out-of-bounds reads or writes in `src/` or in
  `set_state`/`get_state`; under-filled output once a count exceeds `MKL_INT_MAX`; a data race or deadlock
  on a shared generator; a wrong distribution (shifted support, wrong method constant).
- **High**: a seeded-stream change with no CHANGELOG line naming the streams; a NumPy-compatibility break in
  `interfaces/` or the public API with no deprecation; a regression test that also passes on master; a new
  integer path that hangs or fails for `WH`, `MCG31`, `R250` or `MRG32K3A`; a packaging change that breaks
  `pip check`, the conda build, or the MSVC branch of `meson.build`; a missing CHANGELOG entry for a
  user-visible change.
- **Medium**: docstring Parameters/Returns no longer matching behaviour; CHANGELOG link to the wrong number
  or an inaccurate entry; per-call overhead added on a scalar fast path; a large allocation with no chunking;
  workflow hardening gaps (unpinned action, write token on `pull_request`, missing `timeout-minutes`).
- **Low (nit)**: wording, comment accuracy, PR title cut off in the merge commit. At most 3 low findings per
  review.

## Always check
1. Flag a new or changed call into MKL VSL (`vdRng*`, `viRng*`, `vsl*`) when a parameter value MKL rejects
   can reach it (for example `lam == 0`, `p == 0`, `p == 1`, NaN, an empty `mean`) on any path: scalar, array,
   or another distribution that calls the kernel internally. The output buffer comes from `np.empty`, so a
   rejected call returns garbage. `assert(err == VSL_STATUS_OK)` does not count as a check, because
   `meson.build` builds with `-DNDEBUG`.
2. Flag a VSL call whose element count can pass `MKL_INT_MAX`. The count to check is the elements MKL writes
   (`n * dim` for multinormal, `n * k` for multinomial), not the vectors. In chunk loops, check that any
   post-pass (such as geometric's `+1`) covers every chunk, not only the last.
3. Flag new uses of `viRngUniformBits32/64` that have no fallback for `VSL_RNG_ERROR_BRNG_NOT_SUPPORTED`.
   `WH`, `MCG31`, `R250` and `MRG32K3A` return it, and an unchecked retry loop hangs. Tests must cover
   `_ALL_BRNGS`.
4. Flag a diff that changes what a fixed seed produces (a different MKL method, draw count, draw order, or
   reconstruction such as `low + u*(high-low)`) when the CHANGELOG entry does not name the affected
   functions and paths and say which paths are unchanged.
5. Flag code in `mklrand.pyx` that uses `self.internal_state` without holding `self.lock`, either directly
   (`with self.lock:`) or through a helper that takes the lock itself (e.g. `vec_cont0_array`); first-time setup in
   `__init__`, before any other thread can reach the generator, is exempt. Flag
   `operator.index`, `np.asarray`, `astype`, or any user-object conversion that runs while the lock is held,
   because it can re-enter the same generator and deadlock.
6. Flag behaviour that differs from legacy `numpy.random` and name the NumPy behaviour. Examples: the
   support of the result (geometric starts at 1), Python scalar vs 0-d array for scalar inputs, dtype,
   boundary values NumPy accepts (`logseries(p=0)`), and `size=()` with array bounds.
7. When a bug is fixed in one member of a family, check the siblings for the same bug and flag those not
   fixed: ICDF/BoxMuller/BoxMuller2 kernels, `randint` and `randint_untyped`, scalar and array-parameter
   paths, `__init__` and `seed`.
8. Flag a regression test that would pass without the fix. Typical cases: a constant parameter array
   (`scale * x.flat[0]` gives the same output), checking only that values are finite or in range, only the
   default `method=`, small sizes for a large-count bug (then ask for the manual large-size check in the
   PR), or `assert_array_equal` without `strict=True` when the dtype matters.
9. Flag NumPy-2-only names (`np.long`, newer keywords) in runtime code. `pyproject.toml` allows
   `numpy>=1.26.4`, but no CI job runs below NumPy 2. Flag code that assumes C `long` is 64-bit, because it
   is 32-bit on Windows.
10. Flag a narrow-dtype range computed in a wider signed type and never cast back to the unsigned type
    (`hi - lo` for int8/int16). This is the cause of the past out-of-range randint values.
11. Flag a change to accepted arguments (stricter validation, a new `ValueError`, a new warning) or to
    return type when there is no CHANGELOG line, even if it fixes a bug.
12. Flag a new public name that is missing from `__all__` (in `mkl_random/__init__.py` or
    `interfaces/numpy_random.py`), the interfaces README, or the docs.
13. Flag a performance claim in a `perf:` PR that has no before/after timings and no statement that seeded
    output is unchanged.

## By type of change
### C++ kernels (`mkl_random/src/`)
- Check the VSL status on every call, the MKL_INT chunking, and the guards for degenerate parameters (items 1–3).
- Large scratch buffers sized by `len` must be reused in chunks. A single `2*len` allocation with no failure path is not acceptable.
- A kernel change must be coordinated with its caller in `mklrand.pyx`, and a changed method constant is a stream change.
- Non-obvious bookkeeping (a saved `total`/`out` before a chunk loop, overflow markers such as MKL's `INT_MIN`) needs a one-line comment and a test that pins it.

### Cython extension (`mkl_random/mklrand.pyx`)
- Check lock coverage and re-entrancy (item 5), and the Python-level cost on scalar calls.
- Docstrings: the Returns type (`ndarray or scalar`, `numpy.int64` vs `int`), the valid range (`> 0` vs `>= 0`), and the `method` names must match the code in the same diff.
- Unsupported `method` values warn and fall back. Check that the warning lists the methods the function supports.

### NumPy interface and patching (`interfaces/`, `_patch_numpy.py`, `patch.py`, `with_patch.py`, `__main__.py`)
- Signatures and return types must match legacy `numpy.random`. Overrides must forward only arguments the parent accepts.
- Additions to `__all__` change what patching replaces. They need a README update and a test.
- Patch and restore must stay balanced per thread, and the `.pth` install/uninstall must be idempotent.

### Tests (`mkl_random/tests/`)
- Apply item 8. Seed every generator. Patching tests restore in `try/finally` in the same thread.
- Free-threading tests: one shared generator, a barrier, gated to free-threaded builds, and checked against a serial reference.
- `third_party/` tracks NumPy's `numpy/random/tests`. A changed expected value or a new skip is a compatibility difference to call out.

### CHANGELOG and release/version PRs
- Entries go under `## [dev]` with one section of each kind and no doubled blank lines. Links are `[gh-NNN](https://github.com/IntelPython/mkl_random/pull/NNN)` with the PR's own number.
- Leave out test-only and internal changes. `Removed` is only for features users lose.
- Release PR: the section is dated `(MM/DD/YYYY)`. `docs/source/conf.py` `release` equals `mkl_random/_version.py`. Stream-change statements stay true across the whole release ("all other streams are unaffected" usually is not).
- A PR that fixes a reported issue should close it (`Closes #NNN`).

### Build and packaging (`meson.build`, `pyproject.toml`, `conda-recipe/`)
- Version floors must agree across `pyproject.toml`, `meson.build` and `meta.yaml`.
- Keep the run-time `pin_compatible('mkl')`. Do not add a PyPI `mkl` runtime dependency.
- `bld.bat` uses `if errorlevel 1 exit 1`. `MKL_LINK=sdl` stays unless the change is called out as user-visible.
- New modules and sources must be listed in `meson.build`. The docs maintenance page must follow build changes.

### CI and scripts (`.github/workflows/`, `ci/`)
- Actions are SHA-pinned with a correct version comment. Permissions are minimal. There are no write tokens or secrets in `pull_request` runs.
- `cancel-in-progress` applies only to `pull_request` runs, because Jenkins waits on master runs.
- Scripts in `ci/` must not install into the base environment or reuse a non-empty work directory.
- Do not remove a diagnostic step unless something else gives the same hint.

### Docs and benchmarks
- New examples must not use the deprecated `mkl_random.RandomState`. Rendered pages must not show lint markers.
- Benchmarks: a changed seed, thread default or warmup must be stated. Comments must not attribute MKL's internal algorithm switching to mkl_random.

### Bot PRs (dependabot, pre-commit autoupdate)
- Version-only bumps need almost nothing. Check only that the SHA and its version comment agree.

## Do not report
- Anything pre-commit already enforces: black, isort, flake8 (with docstrings, bugbear), clang-format,
  cython-lint, codespell, pylint `--errors-only`, shellcheck, actionlint, gitleaks, end-of-file and
  whitespace hooks.
- Copyright years in file headers. They follow the project license, not the file's creation date.
- Requests for tests of private helpers (`choose_method` and similar). The suite tests public behaviour.
- The deprecated `RandomState` in the existing `docs/source/reference/<brng>.rst` pages, unless the diff
  copies it.
- Duplicate CI scripts across the IntelPython mkl_* repositories. Each repository deliberately carries its
  own CI.
- Follow-ups that the author has already scoped to a named later PR or issue, when this change does not need
  them; a regression this change introduces, or an unfixed sibling of the bug it fixes, is still reported.
- A missing-tests warning on PRs that change only CI, workflow, docs or agent-guidance files.
- A failing internal `CI` check (Intel Jenkins, cicd.intel.com) when its logs are not available. Say once
  that it cannot be assessed. Do not speculate.
- Formats that are already correct: the CHANGELOG date is `MM/DD/YYYY`, and `meson >=1.8.3` and
  `meson-python >=0.16.0` are different packages, so different floors are not a mismatch.

## Evidence bar
- Cite file:line for every behavioural claim. For numerical or precision claims, give the input that fails
  (seed, parameters, dtype, `brng`, `method`) and the observed vs expected value.
- Do not claim a NumPy incompatibility without naming the `numpy.random.RandomState` behaviour it differs
  from.
- For MKL-limit or BRNG-support claims, name the MKL routine and the BRNG or count that triggers it.
- For statistical claims (wrong distribution), say what test would show it, for example the draw count at
  which a chi-square test against the exact pmf detects it. Do not assert bias from a few samples.
