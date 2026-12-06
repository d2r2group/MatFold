"""Split labels and the choice of held-out (test or validation) labels.

Public constants:

- `VALID_SPLIT_TYPES`, `SPLIT_LABEL_COLUMNS` and `MULTI_LABEL_SPLIT_TYPES` are read-only.
- `GREEDY_FILL_ATTEMPTS` and `SEARCH_CHECK_BUDGET` may be set, as
  `MatFold.labels.GREEDY_FILL_ATTEMPTS = ...`; they are read at split time. The split JSON of a
  train/validation/test split records `GREEDY_FILL_ATTEMPTS`.
"""

from __future__ import annotations
import math
from typing import Any

import numpy as np
import pandas as pd


# Split type names and aliases (underscores removed), mapped to their label column. Read-only.
VALID_SPLIT_TYPES = {
    "index": "index",
    "random": "index",
    "structureid": "structureid",
    "structure": "structureid",
    "composition": "composition",
    "comp": "composition",
    "chemsys": "chemsys",
    "chemicalsystem": "chemsys",
    "sgnum": "sgnum",
    "spacegroup": "sgnum",
    "spacegroupnumber": "sgnum",
    "pointgroup": "pointgroup",
    "pg": "pointgroup",
    "pointgroupnumber": "pointgroup",
    "pointgroupsymbol": "pointgroup",
    "pgsymbol": "pointgroup",
    "crystalsys": "crystalsys",
    "crystalsystem": "crystalsys",
    "elements": "elements",
    "elems": "elements",
    "periodictablerows": "periodictablerows",
    "ptrows": "periodictablerows",
    "periodictablegroups": "periodictablegroups",
    "ptgroups": "periodictablegroups",
}

# Label columns that `MatFold` adds to `df` (kept in the splits with `keep_splitlabel_cols=True`).
# Read-only.
SPLIT_LABEL_COLUMNS = (
    "structureid",
    "composition",
    "chemsys",
    "sgnum",
    "pointgroup",
    "crystalsys",
    "elements",
    "nelements",
    "periodictablerows",
    "periodictablegroups",
)

# Split types whose materials carry several labels (a material goes to test if any is held out).
# Read-only.
MULTI_LABEL_SPLIT_TYPES = ("elements", "periodictablerows", "periodictablegroups")

# Test-label selection (`_select_test_labels`): greedy fill attempts, each on a fresh shuffle,
# before the combination search; and the number of label sets the search may check. Both may be
# set (`MatFold.labels.GREEDY_FILL_ATTEMPTS = ...`) and are read at split time.
GREEDY_FILL_ATTEMPTS = 50
SEARCH_CHECK_BUDGET = 100_000

# Slack when turning fractions into material counts, so that float error (e.g.
# `(0.2 - 0.05) * 100 = 15.000000000000002`) never moves a bound past a whole count.
_COUNT_BOUND_EPS = 1e-6

# Number of set bits of each byte value, to count materials in packed bit rows.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def _canonical_split_type(split_type: str) -> str:
    """Return the label column of `split_type`, one of its aliases with any underscores.

    :raises ValueError: If `split_type` is not a known split type.
    """
    key = split_type.replace("_", "")
    if key not in VALID_SPLIT_TYPES:
        raise ValueError(
            f"Error: `split_type` must be one of the following: {VALID_SPLIT_TYPES.keys()}.",
        )
    return VALID_SPLIT_TYPES[key]


def _kept_indices(df: pd.DataFrame, keep_n_elements_in_train: list[int]) -> list:
    """Return the indices of the materials of `df` with a number of elements in `keep_n_elements_in_train`."""
    return list(df[df["nelements"].isin(keep_n_elements_in_train)].index)


def _has_any_label(df: pd.DataFrame, split_type: str, labels: list) -> pd.Series:
    """Return a boolean Series: whether each row of `df` holds any of `labels` (of `split_type`)."""
    label_set = set(labels)
    if split_type in MULTI_LABEL_SPLIT_TYPES:
        return (
            df[split_type].map(lambda row: not label_set.isdisjoint(row)).astype(bool)
        )
    return df[split_type].isin(label_set)


def _get_unique_split_possibilities(
    df: pd.DataFrame,
    keep_n_elements_in_train: list[int],
    split_type: str,
) -> list[str]:
    """Determines the list of possible unique split labels for the given `split_type`.

    If a specific split possibility contains *only* entries that are part of `keep_n_elements_in_train`,
    then this function will not return it as a split possibility.

    :param df: DataFrame containing the dataset.
    :param keep_n_elements_in_train: List of number of elements for which the corresponding materials are kept
    in the train set by default (i.e., not k-folded). For example, '2' will keep all binaries in the training set.
    :param split_type: String specifying the splitting type.
    :return: List of unique split labels.
    """
    if len(keep_n_elements_in_train) > 0:
        df = df[~df["nelements"].isin(keep_n_elements_in_train)]
    if split_type in MULTI_LABEL_SPLIT_TYPES:
        return sorted({item for sublist in df[split_type] for item in sublist})
    return sorted(set(df[split_type]))


def _get_split_set_indices(
    df: pd.DataFrame,
    split_set: list[str] | set[str],
    default_indices: list[int],
    split_type: str,
    all_must_be_in_split_set: bool = False,
) -> list[int]:
    """Get the indices for `df` entries that contain label(s) specified in `split_set` (minus the `default_indices`).

    :param df: DataFrame containing the dataset.
    :param split_set: List of split set labels (e.g., spacegroups).
    :param default_indices: List of indices that are part of the training set by default.
    :param split_type: String specifying the splitting type.
    :param all_must_be_in_split_set: If True, only return indices where all entries in `split_set` are present.
    True used for training sets of elemental-type splits, False for test sets of the same.
    :return: List of indices for the specified split set.
    """
    if len(split_set) == 0:
        return []
    if split_type not in MULTI_LABEL_SPLIT_TYPES:
        in_split_set = df[split_type].isin(split_set)
    else:
        label_set = set(split_set)
        holds = all if all_must_be_in_split_set else any
        in_split_set = (
            df[split_type]
            .map(lambda row: holds(e in label_set for e in row))
            .astype(bool)
        )
    return sorted(set(df.index[in_split_set.to_numpy()]) - set(default_indices))


def _get_train_test_indices(
    df: pd.DataFrame,
    train_set: list[str] | set[str],
    test_set: list[str] | set[str],
    default_train_indices: list[int] | None,
    default_test_indices: list[int] | None,
    split_type: str,
) -> tuple[list[int], list[int]]:
    """Determine the split indices based in the specified `split_type` and train and test sets.

    The returned split indices do not include `default_train_indices`
    (they are added later, in `_create_and_save_split_dfs`).

    :param df: DataFrame containing the dataset.
    :param train_set: Training set options (e.g., list of spacegroups in the training set).
    :param test_set: Test set options.
    :param default_train_indices: List of indices that are part of the training set by default.
    :param default_test_indices: List of indices that are part of the test set by default.
    :param split_type: String specifying the splitting type.
    :return: Tuple of train and test indices lists.
    """
    if default_train_indices is None:
        default_train_indices = []
    if default_test_indices is None:
        default_test_indices = []
    if set(test_set) & set(train_set):
        raise ValueError(
            "Error. The train and test sets have overlapping split labels."
        )
    train_indices = _get_split_set_indices(
        df,
        train_set,
        default_train_indices + default_test_indices,
        split_type,
        all_must_be_in_split_set=True,
    )
    test_indices = _get_split_set_indices(
        df,
        test_set,
        default_train_indices + default_test_indices,
        split_type,
        all_must_be_in_split_set=False,
    )
    if set(train_indices) & set(test_indices):
        raise ValueError("Error. The train and test sets have overlapping indices.")
    return train_indices, test_indices


class _LabelCoverage:
    """Count the materials that a set of candidate labels sends to test.

    Materials in `excluded_indices` (the fixed train/test sets) are not counted. Single-label
    types: labels don't overlap, so a set's count is the sum of per-label counts (no
    materials x labels matrix, which `index` or `composition` would make far too large).
    Multi-label types: one packed bit row per label over the materials, so a set's count is
    the popcount of the OR of its rows.

    A "state" is the running coverage of a set of labels: an int for single-label types, a
    packed bit row for multi-label types.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        split_type: str,
        labels: list,
        excluded_indices: set[int],
    ) -> None:
        """Index the materials of `df` not in `excluded_indices` by the `labels` they hold."""
        free = df.loc[~df.index.isin(list(excluded_indices)), split_type]
        position = {label: i for i, label in enumerate(labels)}
        self.n_labels = len(labels)
        self.multi_label = split_type in MULTI_LABEL_SPLIT_TYPES
        if self.multi_label:
            exploded = free.reset_index(drop=True).explode()
            columns = exploded.map(position)
            known = columns.notna().to_numpy()
            bits = np.zeros((len(labels), len(free)), dtype=bool)
            bits[
                columns[known].astype(int).to_numpy(), exploded.index[known].to_numpy()
            ] = True
            self._rows = np.packbits(bits, axis=1)
        else:
            counts = free.value_counts()
            self._counts = [int(counts.get(label, 0)) for label in labels]

    def empty(self) -> Any:
        """Return the state of the empty label set."""
        return np.zeros(self._rows.shape[1], dtype=np.uint8) if self.multi_label else 0

    def add(self, state: Any, label_index: int) -> Any:
        """Return `state` with the label at `label_index` added."""
        if self.multi_label:
            return state | self._rows[label_index]
        return state + self._counts[label_index]

    def count(self, state: Any) -> int:
        """Return the number of materials covered by `state`."""
        return int(_POPCOUNT[state].sum()) if self.multi_label else state

    def count_of(self, label_indices: tuple[int, ...]) -> int:
        """Return the number of materials covered by the labels at `label_indices`."""
        if self.multi_label:
            if not label_indices:
                return 0
            return self.count(
                np.bitwise_or.reduce(self._rows[list(label_indices)], axis=0)
            )
        return sum(self._counts[i] for i in label_indices)


def _select_test_labels(
    coverage: _LabelCoverage,
    n_default_test: int,
    n_total: int,
    test_fraction: float,
    fraction_tolerance: float,
    n_test_min: int,
    rng: np.random.Generator,
) -> tuple[list[int], str]:
    """Choose the test labels: a greedy random fill, then (single-label types) a smallest-first
    fill, then a budgeted combination search.

    The fraction bounds become whole material counts (with a small slack for float error), so a
    test set exactly at `test_fraction - fraction_tolerance` or `test_fraction + fraction_tolerance`
    is accepted at either end.

    Greedy fill: shuffle the labels with `rng` and walk them once. Skip a label if the test
    fraction would exceed `test_fraction + fraction_tolerance`; otherwise add it if fewer than
    `n_test_min` labels are chosen, or if it brings the fraction strictly closer to
    `test_fraction`. Success: the fraction is within `fraction_tolerance` and at least
    `n_test_min` labels are chosen. Otherwise reshuffle, up to `GREEDY_FILL_ATTEMPTS` times.

    Smallest-first fill (single-label types only): start from the `n_test_min` smallest labels,
    which decides exactly whether `n_test_min` labels fit under the upper bound, then add the
    other labels by the greedy rule, in a shuffled order.

    Search: walk combinations of `n_test_min` or more labels (in a shuffled order, smallest
    first) and return the first within `fraction_tolerance`. Adding a label never shrinks the
    test set, so a partial combination already above the upper bound is not extended, and once
    every combination of some size is above it, larger sizes are not tried. Each extension
    counts as one check, up to `SEARCH_CHECK_BUDGET`.

    :param coverage: Material counts of the candidate labels.
    :param n_default_test: Number of materials in test by default (`default_test`).
    :param n_total: Number of materials being split.
    :param test_fraction: Requested test fraction.
    :param fraction_tolerance: Allowed deviation from `test_fraction`.
    :param n_test_min: Minimum number of test labels.
    :param rng: Random generator for the shuffles.
    :return: Indices of the chosen labels and the method that found them (`"greedy"`,
    `"smallest_first"` or `"search"`).
    :raises ValueError: If no combination exists or the search runs out of its budget.
    """
    # Target and bounds as numbers of covered (non-default) test materials.
    target = test_fraction * n_total - n_default_test
    lower = (
        math.ceil((test_fraction - fraction_tolerance) * n_total - _COUNT_BOUND_EPS)
        - n_default_test
    )
    upper = (
        math.floor((test_fraction + fraction_tolerance) * n_total + _COUNT_BOUND_EPS)
        - n_default_test
    )
    hint = "Lower `n_test_min` (or `n_validation_min`) or raise `fraction_tolerance`."
    no_combination = ValueError(
        f"No combination of split labels gives a test fraction of {test_fraction} within "
        f"tolerance {fraction_tolerance} with at least {n_test_min} labels. {hint}"
    )

    def succeeded(state: Any, chosen: list[int]) -> bool:
        return lower <= coverage.count(state) <= upper and len(chosen) >= n_test_min

    for _ in range(GREEDY_FILL_ATTEMPTS):
        state, chosen = _greedy_fill(
            coverage,
            coverage.empty(),
            [],
            rng.permutation(coverage.n_labels).tolist(),
            target,
            upper,
            n_test_min,
        )
        if succeeded(state, chosen):
            return chosen, "greedy"

    if not coverage.multi_label:
        filled = _smallest_first_fill(coverage, target, upper, n_test_min, rng)
        if filled is None:
            raise no_combination
        if succeeded(*filled):
            return filled[1], "smallest_first"

    found = _search_test_labels(
        coverage, n_test_min, lower, upper, rng.permutation(coverage.n_labels).tolist()
    )
    if found is None:
        raise no_combination
    if found == "budget":
        raise ValueError(
            f"No split labels found such that the test fraction is {test_fraction} within "
            f"tolerance {fraction_tolerance} with at least {n_test_min} labels: the greedy "
            f"fill failed {GREEDY_FILL_ATTEMPTS} times and the combination search gave up "
            f"after {SEARCH_CHECK_BUDGET} checks. {hint}"
        )
    return found, "search"


def _greedy_fill(
    coverage: _LabelCoverage,
    state: Any,
    chosen: list[int],
    order: list[int],
    target: float,
    upper: int,
    n_test_min: int,
) -> tuple[Any, list[int]]:
    """Walk the label indices in `order` by the greedy rule, from `chosen` with coverage `state`.

    A label is skipped if the coverage would exceed `upper`; otherwise it is added if fewer than
    `n_test_min` labels are chosen, or if it brings the coverage strictly closer to `target`.

    :return: The final coverage state and chosen label indices (`chosen`, extended).
    """
    distance = abs(coverage.count(state) - target)
    for i in order:
        new_state = coverage.add(state, i)
        new_count = coverage.count(new_state)
        if new_count > upper:
            continue
        new_distance = abs(new_count - target)
        if len(chosen) < n_test_min or new_distance < distance:
            state, distance = new_state, new_distance
            chosen.append(i)
    return state, chosen


def _smallest_first_fill(
    coverage: _LabelCoverage,
    target: float,
    upper: int,
    n_test_min: int,
    rng: np.random.Generator,
) -> tuple[Any, list[int]] | None:
    """Fill from the `n_test_min` smallest labels (single-label types), then by the greedy rule.

    Labels don't overlap, so the `n_test_min` smallest cover the fewest materials of any
    `n_test_min` labels: if they exceed `upper`, no valid set exists. The other labels are then
    walked in a shuffled order by `_greedy_fill`; labels of equal size are taken in random order.

    :return: The coverage state and chosen label indices, or `None` if no `n_test_min` labels
    fit under `upper`.
    """
    if n_test_min > coverage.n_labels:
        return None
    order = rng.permutation(coverage.n_labels).tolist()
    smallest = sorted(order, key=lambda i: coverage.count_of((i,)))[
        :n_test_min
    ]  # stable sort
    state = coverage.count_of(tuple(smallest))
    if state > upper:
        return None
    smallest_set = set(smallest)
    rest = [i for i in order if i not in smallest_set]
    return _greedy_fill(
        coverage, state, list(smallest), rest, target, upper, n_test_min
    )


def _search_test_labels(
    coverage: _LabelCoverage,
    n_test_min: int,
    lower: int,
    upper: int,
    order: list[int],
) -> list[int] | str | None:
    """Return the first combination (in `order`, smallest first) covering `lower`..`upper` materials.

    Combinations of each size are walked depth first in lexicographic order of their positions
    in `order`; a partial combination covering more than `upper` materials is not extended
    (coverage only grows), and if no combination of a size stays within `upper`, the search
    ends. Every coverage computed counts as one check.

    :return: The label indices found, `"budget"` if `SEARCH_CHECK_BUDGET` checks ran out first,
    or `None` if no combination of `n_test_min` or more labels fits.
    """
    n_labels = len(order)
    n_checks = 0
    for size in range(max(n_test_min, 1), n_labels + 1):
        fits_upper = False
        positions: list[int] = []  # positions in `order` of the partial combination
        states = [coverage.empty()]  # coverage of each prefix of `positions`
        next_position = 0
        while True:
            depth = len(positions)
            if next_position <= n_labels - (size - depth):
                if n_checks == SEARCH_CHECK_BUDGET:
                    return "budget"
                n_checks += 1
                state = coverage.add(states[-1], order[next_position])
                count = coverage.count(state)
                if count <= upper:
                    if depth + 1 == size:
                        fits_upper = True
                        if count >= lower:
                            return [order[p] for p in positions] + [
                                order[next_position]
                            ]
                    else:
                        positions.append(next_position)
                        states.append(state)
                next_position += 1
                continue
            if not positions:
                break
            next_position = positions.pop() + 1
            states.pop()
        if not fits_upper:
            return None
    return None
