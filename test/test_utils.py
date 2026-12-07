"""Test utility functions for MatFold package."""

import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

from MatFold import MatFold
from MatFold.data import _create_and_save_split_dfs
from MatFold.labels import VALID_SPLIT_TYPES, _canonical_split_type
from MatFold.utils import (
    _KFold,
    _check_split_dfs,
    _check_split_indices_passed,
    _validate_inputs,
    _validate_train_validation_test_fractions,
)

TEST_DIR = Path(__file__).parent


@pytest.fixture
def load_sgnum_test_data():
    """Load the sgnum test `bulk_dict` and `df`."""
    with open(TEST_DIR / "test_sgnum.json", "r") as fp:
        cifs = json.load(fp)
    data = pd.read_csv(TEST_DIR / "test_sgnum.csv", header=0)
    return cifs, data


def test_validate_inputs(load_sgnum_test_data):
    """Test the _validate_inputs function by checking if it raises ValueError for invalid inputs."""
    cifs, data = load_sgnum_test_data
    mfc = MatFold(
        data,
        cifs,
        return_frac=1,
        keep_splitlabel_cols=False,
        always_include_n_elements=None,
    )
    with pytest.raises(ValueError):
        _validate_inputs(None, None, None, "spgnum", None)
    for limit in [0.0, 1.0, -0.5, 1.5]:
        with pytest.raises(ValueError):
            _validate_inputs(mfc.df, limit, 0.5, "spgnum", [])
        with pytest.raises(ValueError):
            _validate_inputs(mfc.df, 0.5, limit, "spgnum", [])
    for split_type in VALID_SPLIT_TYPES.keys():
        _validate_inputs(mfc.df, 0.5, 0.5, split_type, None)
    _validate_inputs(mfc.df, 0.5, 0.5, "sgnum", [1])
    with pytest.raises(
        ValueError, match="greater than or equal to `fraction_lower_limit`"
    ):
        _validate_inputs(mfc.df, 0.2, 0.3, "sgnum", None)
    with pytest.raises(ValueError):
        _validate_inputs(mfc.df, 0.5, 0.5, "spgnum", [4])


def test_check_split_indices_passed():
    """Test the _check_split_indices_passed function."""
    with pytest.raises(ValueError, match=r"\(1 indices in common\)"):
        _check_split_indices_passed([0, 1, 2], [2, 3, 4], None)
    for train, test in [([], [2, 3, 4]), ([0, 1, 2], []), ([], [])]:
        with pytest.warns(UserWarning, match="is empty and split cannot be created"):
            assert not _check_split_indices_passed(train, test, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _check_split_indices_passed([0, 1, 2, 3], [4], 0.3)
    with pytest.warns(UserWarning, match="smaller than test set size"):
        assert not _check_split_indices_passed([0], [1, 2, 3, 4], 0.3)


def test_validate_train_validation_test_fractions():
    """Test the _validate_train_validation_test_fractions function."""
    with pytest.raises(ValueError):
        _validate_train_validation_test_fractions(1.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        _validate_train_validation_test_fractions(0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        _validate_train_validation_test_fractions(0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        _validate_train_validation_test_fractions(0.5, 0.5, None)
    with pytest.raises(ValueError):
        _validate_train_validation_test_fractions(0.5, 0.3, 0.19)
    # Train omitted: the rest after validation and test.
    assert _validate_train_validation_test_fractions(None, 0.5, 0.1) == pytest.approx(
        (0.4, 0.5, 0.1)
    )
    with pytest.raises(ValueError):
        _validate_train_validation_test_fractions(None, 0.5, 0.5)
    for fraction in [0.0, 1.0, -0.5, 1.5, 0.5]:
        with pytest.raises(ValueError):
            _validate_train_validation_test_fractions(fraction, fraction, fraction)
        with pytest.raises(ValueError):
            _validate_train_validation_test_fractions(fraction, fraction, 0.1)
        with pytest.raises(ValueError):
            _validate_train_validation_test_fractions(fraction, 0.1, 0.1)
        with pytest.raises(ValueError):
            _validate_train_validation_test_fractions(0.1, fraction, 0.1)
        with pytest.raises(ValueError):
            _validate_train_validation_test_fractions(0.1, 0.1, fraction)
        with pytest.raises(ValueError):
            _validate_train_validation_test_fractions(0.1, fraction, fraction)
        with pytest.raises(ValueError):
            _validate_train_validation_test_fractions(fraction, 0.1, fraction)


def test_create_and_save_split_dfs(load_sgnum_test_data, tmp_path):
    """`_create_and_save_split_dfs` writes `<path_base>.train.csv` and `.test.csv` with the `cols_to_keep`."""
    cifs, data = load_sgnum_test_data
    mfc = MatFold(
        data,
        cifs,
        return_frac=1,
        keep_splitlabel_cols=False,
        always_include_n_elements=None,
    )
    path_base = tmp_path / "testdfs"
    cols_to_keep = ["mpid", "sgnum_col"]
    traindf, testdf = _create_and_save_split_dfs(
        mfc.df,
        [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [16, 17, 18],
        [2, 3],
        [14, 15],
        cols_to_keep,
        path_base,
    )
    assert len(mfc.df.index) == len(traindf.index) + len(testdf.index)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "testdfs.test.csv",
        "testdfs.train.csv",
    ]
    # Check saved files contain same information as the returned DataFrames (for cols_to_keep)
    traindf_file = pd.read_csv(tmp_path / "testdfs.train.csv", header=0)
    testdf_file = pd.read_csv(tmp_path / "testdfs.test.csv", header=0)
    assert traindf.loc[:, cols_to_keep].reset_index(drop=True).equals(traindf_file)
    assert testdf.loc[:, cols_to_keep].reset_index(drop=True).equals(testdf_file)


def test_check_split_dfs(load_sgnum_test_data):
    """Test the _check_split_dfs function by checking if it raises ValueError for invalid DataFrames."""
    cifs, data = load_sgnum_test_data
    mfc = MatFold(
        data,
        cifs,
        return_frac=1,
        keep_splitlabel_cols=False,
        always_include_n_elements=None,
    )
    cols_to_keep = ["mpid", "sgnum_col"]
    # Check ValueError for case where the sum of the dfs is not equal to the original DataFrame
    with pytest.raises(ValueError):
        traindf, testdf = _create_and_save_split_dfs(
            mfc.df,
            [0, 1, 4, 5, 6, 7, 8, 9, 10, 11],
            [16, 17, 18],
            [2, 3],
            [14, 15],
            cols_to_keep,
            None,
        )
        _check_split_dfs(mfc.df, [traindf, testdf])
    # Check ValueError for case where the either DataFrame has overlapping indices in themselves
    with pytest.raises(ValueError):
        traindf, testdf = _create_and_save_split_dfs(
            mfc.df,
            [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12],
            [16, 17, 18],
            [2, 3],
            [14, 15],
            cols_to_keep,
            None,
        )
        _check_split_dfs(mfc.df, [traindf, testdf])
    with pytest.raises(ValueError):
        traindf, testdf = _create_and_save_split_dfs(
            mfc.df,
            [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [16, 17, 18],
            [2, 3, 3],
            [14, 15],
            cols_to_keep,
            None,
        )
        _check_split_dfs(mfc.df, [traindf, testdf])
    # Check that there is no overlapping splits in the subsets
    with pytest.raises(ValueError):
        traindf, testdf = _create_and_save_split_dfs(
            mfc.df,
            [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16],
            [16, 17, 18],
            [2, 3],
            [14, 15],
            cols_to_keep,
            None,
        )
        _check_split_dfs(mfc.df, [traindf, testdf])
    # Check valid case
    traindf, testdf = _create_and_save_split_dfs(
        mfc.df,
        [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [16, 17, 18],
        [2, 3],
        [14, 15],
        cols_to_keep,
        None,
    )
    _check_split_dfs(mfc.df, [traindf, testdf])


def test_kfold():
    """Test the _KFold class by checking if it creates the correct number of splits with no overlap."""
    kf = _KFold(n_splits=5, shuffle=True, random_state=42)
    data = pd.DataFrame({"A": range(20), "B": range(20)})
    splits = list(kf.split(data))
    assert len(splits) == 5
    for train_index, test_index in splits:
        assert len(train_index) + len(test_index) == len(data)
        assert set(train_index).isdisjoint(set(test_index))


@pytest.mark.parametrize(
    "n_samples, n_splits, seed, expected",
    [
        (
            7,
            3,
            0,
            [
                ([0, 3, 4, 5], [1, 2, 6]),
                ([1, 2, 4, 5, 6], [0, 3]),
                ([0, 1, 2, 3, 6], [4, 5]),
            ],
        ),
        (
            10,
            4,
            42,
            [
                ([0, 2, 3, 4, 6, 7, 9], [1, 5, 8]),
                ([1, 3, 4, 5, 6, 8, 9], [0, 2, 7]),
                ([0, 1, 2, 3, 5, 6, 7, 8], [4, 9]),
                ([0, 1, 2, 4, 5, 7, 8, 9], [3, 6]),
            ],
        ),
        (
            7,
            3,
            None,
            [
                ([3, 4, 5, 6], [0, 1, 2]),
                ([0, 1, 2, 5, 6], [3, 4]),
                ([0, 1, 2, 3, 4], [5, 6]),
            ],
        ),
    ],
)
def test_kfold_golden(n_samples, n_splits, seed, expected):
    """`_KFold` gives exactly the folds of MatFold v1.3.3 (and scikit-learn), which the nested splits rely on.

    `seed=None` means no shuffle.
    """
    kf = _KFold(n_splits=n_splits, shuffle=seed is not None, random_state=seed)
    folds = [
        (train.tolist(), test.tolist())
        for train, test in kf.split(list(range(n_samples)))
    ]
    assert folds == expected


def test_kfold_invalid_arguments():
    """`_KFold` rejects fewer than 2 folds, more folds than samples, and a seed without shuffling."""
    for n_splits in (1, 2.5):
        with pytest.raises(ValueError, match="at least 2"):
            _KFold(n_splits=n_splits)
    with pytest.raises(ValueError, match="no effect"):
        _KFold(n_splits=2, random_state=0)
    with pytest.raises(ValueError, match="greater than the number of samples"):
        list(_KFold(n_splits=4).split([1, 2, 3]))


def test_canonical_split_type():
    """Aliases, with any underscores, map to their split type; unknown types raise."""
    assert _canonical_split_type("space_group_number") == "sgnum"
    assert _canonical_split_type("pg") == "pointgroup"
    assert all(
        _canonical_split_type(alias) == split_type
        for alias, split_type in VALID_SPLIT_TYPES.items()
    )
    with pytest.raises(ValueError, match="`split_type` must be one of"):
        _canonical_split_type("spgnum")
