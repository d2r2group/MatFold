"""Utility functions for MatFold class that verify input parameters and split indices.

Further contains a minimal `KFold` that gives the same folds as the `KFold` class of
scikit-learn, to remove the package dependency.

BSD 3-Clause License

Copyright (c) 2007-2024 The scikit-learn developers.
All rights reserved.

"""

from __future__ import annotations

import collections
import numbers
import os
import warnings
from collections.abc import Iterator, Sized

import numpy as np
import pandas as pd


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


class KFold:
    """K-fold cross-validation iterator, with the same folds as scikit-learn's `KFold`.

    Each fold is the test set once, while the other k - 1 folds form the training set. The
    first `n_samples % n_splits` folds hold one sample more than the others. With
    `shuffle=True`, the samples are first permuted by `np.random.RandomState(random_state)`.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        shuffle: bool = False,
        random_state: int | None = None,
    ) -> None:
        """Initialize K-Fold cross-validation.

        :param n_splits: Number of folds. Must be at least 2.
        :param shuffle: Whether to shuffle the samples before splitting.
        :param random_state: Seed of the shuffle; must be `None` if `shuffle` is `False`.
        """
        if not isinstance(n_splits, numbers.Integral) or n_splits < 2:
            raise ValueError(
                f"k-fold cross-validation requires an integer `n_splits` of at least 2, got {n_splits!r}."
            )
        if not shuffle and random_state is not None:
            raise ValueError(
                "Setting a `random_state` has no effect since `shuffle` is False."
            )
        self.n_splits = int(n_splits)
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: Sized) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield the sorted train and test indices of each fold of the samples of `X`.

        :raises ValueError: If `n_splits` is larger than the number of samples.
        """
        n_samples = len(X)
        if self.n_splits > n_samples:
            raise ValueError(
                f"Cannot have number of splits n_splits={self.n_splits} greater than the "
                f"number of samples: n_samples={n_samples}."
            )
        order = (
            np.random.RandomState(self.random_state).permutation(n_samples)
            if self.shuffle
            else np.arange(n_samples)
        )
        indices = np.arange(n_samples)
        for fold in np.array_split(order, self.n_splits):
            test_mask = np.zeros(n_samples, dtype=bool)
            test_mask[fold] = True
            yield indices[~test_mask], indices[test_mask]


def _check_split_dfs(
    df: pd.DataFrame,
    df_list: list[pd.DataFrame],
    verbose: bool = True,
) -> None:
    """Check that there are no duplicates or overlaps in dfs in `df_list` and that the number of indices
    in `df` is the same as in the combined dfs in `df_list`

    :param df: DataFrame containing the dataset.
    :param df_list: List of sub dataframes.
    :param verbose: Whether to print out the lengths of the `df_list` dfs.
    :return: None.
    """
    indices_list = [list(sub_df.index) for sub_df in df_list]
    sizes_list = [len(lst) for lst in indices_list]

    if verbose:
        print(
            f"Individual lengths of indices lists = {'+'.join([str(s) for s in sizes_list])} = {sum(sizes_list)}."
            f" Original total length of dataframe indices = {len(df)}",
        )

    duplicates = [
        len([item for item, count in collections.Counter(lst).items() if count > 1])
        for lst in indices_list
    ]
    if np.sum(duplicates) != 0:
        raise ValueError(
            "Error: Duplicate indices detected within individual dfs: ",
            duplicates,
        )

    if len(sum(indices_list, [])) != len(set(sum(indices_list, []))):
        raise ValueError(
            "Error: Some indices in the sub dataframes overlap with each other.",
        )

    if sum(sizes_list) != len(df):
        raise ValueError(
            f"Error: Non-equal num of indices in splits {sum(sizes_list)} vs. original {len(df)}.",
        )


def _create_and_save_split_dfs(
    df: pd.DataFrame,
    train_indices: list[int] | np.typing.NDArray[np.int64],
    test_indices: list[int] | np.typing.NDArray[np.int64],
    default_train_indices: list[int] | np.typing.NDArray[np.int64],
    default_test_indices: list[int] | np.typing.NDArray[np.int64],
    cols_to_keep: list[str],
    path_base: str | os.PathLike | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create train and test dfs and save them as `<path_base>.train.csv` and `<path_base>.test.csv`.

    :param df: DataFrame containing the dataset.
    :param train_indices: List of train indices.
    :param test_indices: List of test indices.
    :param default_train_indices: List of indices that are part of the training set by default.
    :param default_test_indices: List of indices that are part of the test set by default.
    :param cols_to_keep: List of columns to keep in the splits.
    :param path_base: Path of the output files without the `.train.csv` / `.test.csv` ending. If `None`,
    no files are written.
    :return: Tuple of train and test dataframes. Note that the returned dataframes will contain all columns regardless
    of `cols_to_keep` (unlike the saved files which only contain the `cols_to_keep` columns).
    """
    # `list(...)`: the indices may be numpy arrays, for which `+` would add elementwise.
    train_df = df.loc[
        sorted(list(train_indices) + list(default_train_indices)), :
    ].copy()
    test_df = df.loc[sorted(list(test_indices) + list(default_test_indices)), :].copy()
    if path_base is not None:
        train_df.loc[:, cols_to_keep].to_csv(
            f"{os.fspath(path_base)}.train.csv", header=True, index=False
        )
        test_df.loc[:, cols_to_keep].to_csv(
            f"{os.fspath(path_base)}.test.csv", header=True, index=False
        )
    return train_df, test_df


def _validate_train_validation_test_fractions(
    train_fraction: float | None,
    validation_fraction: float | None,
    test_fraction: float | None,
) -> tuple[float, float, float]:
    """Validate train and test fractions and complete them.

    `test_fraction` is required. If `validation_fraction` is omitted, it is the rest after train
    and test (0.0 if train is omitted too); if only `train_fraction` is omitted, it is the rest
    after validation and test.

    :param train_fraction: Fraction of data for training.
    :param validation_fraction: Fraction of data for validation.
    :param test_fraction: Fraction of data for testing.
    :return: Tuple of validated/completed train, validation and test fractions.
    """
    if test_fraction is None:
        raise ValueError("Error: `test_fraction` needs to be defined.")
    if validation_fraction is None and train_fraction is None:
        validation_fraction = 0.0
        train_fraction = 1.0 - test_fraction - validation_fraction
    elif validation_fraction is None:
        validation_fraction = 1.0 - test_fraction - train_fraction
    elif train_fraction is None:
        train_fraction = 1.0 - test_fraction - validation_fraction
    if (
        train_fraction <= 0.0
        or train_fraction >= 1.0
        or validation_fraction < 0.0
        or validation_fraction >= 1.0
        or test_fraction <= 0.0
        or test_fraction >= 1.0
    ):
        raise ValueError(
            "Error: `train_fraction` and `test_fraction` need to be "
            "greater than 0.0 and less than 1.0. `validation_fraction` needs to be "
            "greater than or equal to 0.0 and less than 1.0.",
        )
    if not np.isclose(train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError(
            "Error: `train_fraction` plus `test_fraction` need to be equal to 1.0."
        )
    return train_fraction, validation_fraction, test_fraction


def _validate_inputs(
    df: pd.DataFrame | None,
    fraction_upper_limit: float | None,
    fraction_lower_limit: float | None,
    split_type: str,
    keep_n_elements_in_train: list[int] | None,
) -> None:
    """Validate input parameters of the split methods.

    :param df: DataFrame containing the dataset.
    :param fraction_upper_limit: If a split possibility is represented in the dataset with a fraction above
    this limit then the corresponding indices will be forced to be in the training set by default.
    :param fraction_lower_limit: If a split possibility is represented in the dataset with a fraction below
    this limit then the corresponding indices will be forced to be in the training set by default.
    :param split_type: A split type or one of its aliases (keys of `VALID_SPLIT_TYPES`).
    :param keep_n_elements_in_train: List of number of elements for which the corresponding materials are kept
    in the train set by default (i.e., not k-folded). For example, '2' will keep all binaries in the training set.
    :return: None.
    """
    if fraction_upper_limit is not None and fraction_lower_limit is not None:
        if (
            fraction_upper_limit < 0.0
            or fraction_upper_limit > 1.0
            or fraction_lower_limit < 0.0
            or fraction_lower_limit > 1.0
        ):
            raise ValueError(
                "Error: `fraction_upper_limit` and `fraction_lower_limit` need to be "
                "greater or equal to 0.0 and less or equal to 1.0",
            )
        if fraction_upper_limit < fraction_lower_limit:
            raise ValueError(
                f"Error: `fraction_upper_limit` ({fraction_upper_limit}) needs to be greater than or "
                f"equal to `fraction_lower_limit` ({fraction_lower_limit}).",
            )

    _canonical_split_type(split_type)

    if df is not None and keep_n_elements_in_train is not None:
        for n in keep_n_elements_in_train:
            if n not in df["nelements"].tolist():
                raise ValueError(
                    f"Error: No structure exists in the dataset that contain {n} elements. "
                    f"Adjust `keep_n_elements_in_train` accordingly.",
                )


def _check_split_indices_passed(
    train_indices: list[int],
    test_indices: list[int],
    min_train_test_factor: float | None,
) -> bool:
    """Check if train and test indices are valid.

    :param train_indices: List of train indices.
    :param test_indices: List of test indices.
    :param min_train_test_factor: Minimum factor for train/test size ratio.
    :return: True if valid, False otherwise.
    """
    if len(set(train_indices).intersection(set(test_indices))) != 0:
        raise ValueError(
            f"Error: Training and test indices are not mutually exclusive "
            f"({len(set(train_indices).intersection(test_indices))} indices in common).",
        )
    if min_train_test_factor is not None:
        if len(train_indices) < len(test_indices) * min_train_test_factor:
            warnings.warn(
                f"Train set size ({len(train_indices)}) is smaller than "
                f"test set size times min_train_test_factor ({len(test_indices)} * {min_train_test_factor} = "
                f"{round(len(test_indices) * min_train_test_factor, 2)}).",
                UserWarning,
                stacklevel=4,
            )
            return False
    if len(train_indices) == 0 or len(test_indices) == 0:
        warnings.warn(
            f"Either train (len={len(train_indices)}) or test "
            f"(len={len(test_indices)}) set is empty and split cannot be created.",
            UserWarning,
            stacklevel=4,
        )
        return False
    return True
