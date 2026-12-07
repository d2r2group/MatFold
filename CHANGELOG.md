# Changelog

All notable changes to MatFold are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and MatFold follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-06

v2.0.0 changes the output of almost every split for a given seed. Split JSONs written by v1.3.3 or
earlier cannot be reproduced by v2.0.0: to regenerate them, install `MatFold==1.3.3` (`from_json`
warns when it reads such a JSON).

### Changed (breaking)

- Splits may differ from v1.3.3 for the same seed. Each split call now draws from its own random
  generator seeded with `seed`, so a split depends only on `seed`, the inputs and the call's
  parameters, not on the calls that ran before it. MatFold no longer seeds the global `random` and
  `numpy.random` generators.
- Test and validation labels are now chosen for all split types by a seeded greedy random fill,
  with a bounded combination search as a fallback (it raises once its budget is used up). Frequent
  labels that fit under the target fraction (e.g. Li) can now be held out.
- The split summary replaces `naive_random_split_*` with `split_method_trainval_test` and
  `split_method_train_val` (`"greedy"`, `"smallest_first"` or `"search"`).
- The stored `bulk_dict` checksum changes (a separator after each key), so JSONs written before
  v2.0.0 fail its check under `enforce_checksums=True`. `bulk_dict` keys must be strings.
- Requires Python ≥ 3.11, pymatgen ≥ 2026.9.23 and numpy ≥ 1.26.4. Older pymatgen versions gave
  some materials a point group that contradicts their space group (37 of 1670 rows in the test
  data), so `pointgroup` splits change.
- `cifs_to_dict` removes only the final extension (`a.cif.cif` gives the key `a.cif`, was `a`),
  also reads `.CIF` files, raises on file names that differ only in the case of the extension, and
  returns its keys in file name order.
- `main.py` is split into modules. `SYMPREC` and `cifs_to_dict` move from `MatFold.main` to
  `MatFold.data`; `GREEDY_FILL_ATTEMPTS` and `SEARCH_CHECK_BUDGET` from `MatFold.main`, and
  `VALID_SPLIT_TYPES` from `MatFold.utils`, to `MatFold.labels`. `from MatFold import MatFold,
  cifs_to_dict` is unchanged. `MatFold.utils.KFold` becomes private.
- Materials that `keep_n_elements_in_train` keeps in train but that hold a `default_test` or
  `default_validation` label now raise a `ValueError` up front, as do labels listed in more than one
  of `default_train`, `default_validation` and `default_test`.
- New errors for: an empty `df` or an empty `return_frac` sample, a duplicate `df` index, a `df`
  column named like a split label column (it used to be overwritten silently), an ASE `Atoms`
  without a 3D cell, and `fraction_upper_limit < fraction_lower_limit`. User-reachable runtime
  errors are `ValueError`s instead of bare `Exception`s or `assert`s.

### Added

- `df` columns and `bulk_dict` values may hold pymatgen `Structure`s, ASE-like `Atoms` or numpy
  arrays. The returned DataFrames hold the original objects, and data checksums cover them.
- `create_loo_split` returns `(train_df, test_df)` (was `None`).
- The split JSON records `library_versions` (`pymatgen`, `pymatgen-core`, `spglib`, `numpy`),
  `symprec` and, for train/validation/test splits, `greedy_fill_attempts`. `from_json` warns when
  any of them differ from the installed versions or current values, on a JSON written before
  v2.0.0, and on a JSON without checksums when `enforce_checksums=True`.
- After each split, a check that no held-out label leaks into train.
- The split summary counts the materials that `keep_n_elements_in_train` keeps in train although
  they hold a test or validation label
  (`n_keep_n_elements_in_train_with_test_label`,
  `n_keep_n_elements_in_train_with_validation_label`).
- A warning for `default_*` labels that do not occur in the data.
- CI on Linux, macOS and Windows; releases are built and published to PyPI by GitHub Actions.

### Fixed

- Element-type splits could put materials with held-out elements in train, and splits chosen by
  the old naive branch could miss the requested fractions.
- A failed split call no longer leaves or overwrites a split JSON: the JSON is written only after
  the split succeeds. `from_json` no longer rewrites the JSON it reads.
- `cols_to_keep` is no longer mutated, and `from_json` no longer duplicates label columns when
  `keep_splitlabel_cols=True`.
- A `pathlib.Path` `output_dir` or numpy integer parameters no longer break (and truncate) the
  split JSON.
- `create_loo_split` works for labels containing `/` (e.g. point group `2/m`) and for `index`
  labels; `split_statistics("index")` reports the right fractions.
- `create_nested_splits`: `n_inner_splits=0` gives leave-one-out inner splits in every fold;
  `inner_equals_outer_split_strategy=False` no longer crashes; `keep_n_elements_in_train` with a
  fraction limit no longer raises. Nested summary CSVs list plain labels.
- `create_train_validation_test_splits` accepts a validation and test fraction without a train
  fraction.
- Fraction bounds are inclusive at both ends.
- Nested objects in `as_dict()` (e.g. `Magmom` site properties) no longer break the checksum.
- The message about overlapping indices reports the right count; such warnings use
  `warnings.warn` instead of `print`.
- `split_statistics` is much faster on large datasets.

### Removed

- The deprecated `create_splits` method (use `create_nested_splits`).
- The unused helper `MatFold.utils.collapse`.

## Earlier versions

- [1.3.3] - 2025-11-10: Fixed `validation_fraction=0` in `create_train_validation_test_splits`.
- [1.3.2] - 2025-10-14: Respect `verbose` for one remaining message.
- [1.3.1] - 2025-10-14: Fixed the logged number of labels in the summary JSON (e.g. element splits).
- [1.3.0] - 2025-10-13: Data checksums (`write_data_checksums`, `enforce_checksums`), minimum label
  counts for validation and test sets, `keep_splitlabel_cols`, overrides in `from_json`, fixes to
  element-type train/test splits and their JSON export, and tests.
- [1.2.3] - 2024-11-26: Fixed relative imports.
- [1.2.2] - 2024-11-26: Added the Zenodo reference.
- [1.2.1] - 2024-11-25: Repository housekeeping.
- [1.2.0] - 2024-11-25: Removed the scikit-learn dependency (a minimal `KFold` in `utils.py`).
- [1.1.0] - 2024-09-30: `from_json` regenerates splits from a JSON written alongside each split.
- [1.0.0] - 2024-07-31: First stable release.
- [0.4.1] - 2024-07-20: README and logo; `bulk_df` renamed to `bulk_dict`.
- [0.4.0] - 2024-07-16: `pyproject.toml` packaging and MIT license.
- [0.3.5] - 2024-07-15: `n_outer_splits` or `n_inner_splits` of 0 gives leave-one-out splits.
- [0.3.4] - 2024-07-11: `pointgroup` split type.
- [0.3.3] - 2024-07-06: `default_train_cutoff_fraction` renamed to `fraction_upper_limit`; new
  `fraction_lower_limit`.
- [0.3.2] - 2024-07-03: `create_loo_split`.
- [0.3.1] - 2024-07-02: `periodictablerows` and `periodictablegroups` split types.
- [0.3.0] - 2024-07-02: `inner_equals_outer_split_strategy`, `seed` in `__init__`,
  `min_train_test_factor`.
- [0.2.3] - 2024-06-24: Refactoring, no change in behavior.
- [0.2.2] - 2024-06-09: Input column names kept in output files, a per-split summary file, and a fix
  to `default_train_indices` for element splits.
- [0.2.1] - 2024-05-13: `always_include_n_elements` and `keep_n_elements_in_train`.
- [0.2.0] - 2024-05-08: Crystal system splits and `split_statistics`.
- [0.1.0] - 2024-05-08: First release.

[2.0.0]: https://github.com/d2r2group/MatFold/compare/v1.3.3...v2.0.0
[1.3.3]: https://github.com/d2r2group/MatFold/compare/v1.3.2...v1.3.3
[1.3.2]: https://github.com/d2r2group/MatFold/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/d2r2group/MatFold/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/d2r2group/MatFold/compare/v1.2.3...v1.3.0
[1.2.3]: https://github.com/d2r2group/MatFold/compare/v1.2.2...v1.2.3
[1.2.2]: https://github.com/d2r2group/MatFold/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/d2r2group/MatFold/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/d2r2group/MatFold/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/d2r2group/MatFold/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/d2r2group/MatFold/compare/v0.4.1...v1.0.0
[0.4.1]: https://github.com/d2r2group/MatFold/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/d2r2group/MatFold/compare/v0.3.5...v0.4.0
[0.3.5]: https://github.com/d2r2group/MatFold/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/d2r2group/MatFold/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/d2r2group/MatFold/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/d2r2group/MatFold/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/d2r2group/MatFold/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/d2r2group/MatFold/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/d2r2group/MatFold/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/d2r2group/MatFold/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/d2r2group/MatFold/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/d2r2group/MatFold/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/d2r2group/MatFold/releases/tag/v0.1.0
