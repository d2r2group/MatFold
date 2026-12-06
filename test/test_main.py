"""Tests for the MatFold package's main functionality.

This module contains tests for the core functionality of MatFold, including:
- CIF file conversion
- Split statistics calculation
- Cross-validation split creation (train/validation/test and nested)
- Leave-one-out split creation
- Split JSONs, `from_json` and reproducibility
"""

import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from MatFold import MatFold, cifs_to_dict

TEST_DIR = Path(__file__).parent
TVT = {"train_fraction": 0.6, "validation_fraction": 0.2, "test_fraction": 0.2}
LABEL_COLUMNS = [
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
]


def test_cifs_to_dict():
    """`cifs_to_dict` reads the two cif files of the test directory, keyed by file name."""
    bulk_dict = cifs_to_dict(TEST_DIR)
    assert set(bulk_dict) == {"struc1", "struc2"}
    assert all(value["@class"] == "Structure" for value in bulk_dict.values())


def test_cifs_to_dict_keeps_inner_dots_and_reads_upper_case(tmp_path):
    """Only the final extension is removed, matched case-insensitively; other files are skipped."""
    import shutil

    cif = TEST_DIR / "struc1.cif"
    for name in ["a.cif.cif", "b.CIF", "c.cifx.cif", "d.cifx", "e.txt"]:
        shutil.copy(cif, tmp_path / name)
    assert list(cifs_to_dict(tmp_path)) == ["a.cif", "b", "c.cifx"]


def test_cifs_to_dict_same_name_different_case_raises(tmp_path, monkeypatch):
    """Two files that differ only in the case of `.cif` would share a key, so they raise.

    The listing is stubbed, since a case-insensitive file system cannot hold both files.
    Only `a.CIF` exists on disk: it sorts first, so it is the one read before the clash.
    """
    import shutil

    import MatFold.data as data_module

    shutil.copy(TEST_DIR / "struc1.cif", tmp_path / "a.CIF")
    monkeypatch.setattr(data_module.os, "listdir", lambda _: ["a.cif", "a.CIF"])
    with pytest.raises(ValueError, match="several cif files named `a`"):
        cifs_to_dict(tmp_path)


@pytest.fixture
def load_test_data():
    """Load the test `bulk_dict` and `df`."""
    with open(TEST_DIR / "test.json") as fp:
        cifs = json.load(fp)
    return cifs, pd.read_csv(TEST_DIR / "test.csv", header=None)


def test_symprec_set_on_its_module_is_used(load_test_data, monkeypatch):
    """Setting `MatFold.data.SYMPREC` changes the tolerance `MatFold` passes to pymatgen."""
    import MatFold.data as data_module
    import MatFold.main as main_module

    used = set()
    analyzer = main_module.SpacegroupAnalyzer

    def recording_analyzer(structure, symprec):
        used.add(symprec)
        return analyzer(structure, symprec=symprec)

    monkeypatch.setattr(main_module, "SpacegroupAnalyzer", recording_analyzer)
    monkeypatch.setattr(data_module, "SYMPREC", 0.05)
    cifs, df = load_test_data
    MatFold(df.head(5), cifs)
    assert used == {0.05}


@pytest.fixture(scope="module")
def mf():
    """A `MatFold` instance on the test data that keeps the split label columns."""
    with open(TEST_DIR / "test.json") as fp:
        cifs = json.load(fp)
    return MatFold(
        pd.read_csv(TEST_DIR / "test.csv", header=None), cifs, keep_splitlabel_cols=True
    )


def _label_sets(mf, df, split_type):
    """Return the set of `split_type` labels of each row of `df`, looked up in `mf.df`."""
    return [
        set(v) if isinstance(v, list) else {v} for v in mf.df.loc[df.index, split_type]
    ]


def _assert_partition(mf, *dfs):
    """Assert that `dfs` are disjoint and together hold every row of `mf.df`."""
    indices = [i for df in dfs for i in df.index]
    assert len(indices) == len(set(indices))
    assert sorted(indices) == sorted(mf.df.index)


def test_statistics(load_test_data):
    """`split_statistics` gives the fraction of each of the 7 crystal systems, summing to 1."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    stats = mfc.split_statistics("crystalsys")
    assert len(stats.keys()) == 7
    assert pytest.approx(sum(stats.values()), 0.01) == 1.0


def test_split_synonyms(load_test_data):
    """Aliases (with underscores) give the statistics of their split type; unknown types raise."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    assert mfc.split_statistics("crystalsystem") == mfc.split_statistics("crystalsys")
    stats = mfc.split_statistics("spacegroup_number")
    assert stats == mfc.split_statistics("sgnum")
    assert set(stats) == set(mfc.df["sgnum"])
    with pytest.raises(ValueError):
        mfc.split_statistics("non_existent_split")


def test_split_statistics_keeps_label_type(mf):
    """`split_statistics` counts `index` labels under their int keys."""
    stats = mf.split_statistics("index")
    assert set(stats) == set(mf.df.index)
    assert all(v == pytest.approx(1 / len(mf.df)) for v in stats.values())


@pytest.mark.parametrize(
    "split_type", ["crystalsys", "elements", "periodictablegroups"]
)
def test_split_statistics_counts_materials(mf, split_type):
    """`split_statistics` gives each label's fraction of materials, as a brute-force count does."""
    expected = {}
    for row in mf.df[split_type]:
        for label in set(row) if isinstance(row, list) else {row}:
            expected[label] = expected.get(label, 0) + 1 / len(mf.df)
    stats = mf.split_statistics(split_type)
    assert list(stats) == sorted(expected)
    assert stats == pytest.approx(expected)


@pytest.mark.parametrize("split_type", ["index", "structureid"])
def test_train_test_splits_keep_binaries(load_test_data, split_type):
    """`_create_train_test_splits` keeps every binary in train and meets the test fraction."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    train_df, test_df, train_labels, test_labels, method = (
        mfc._create_train_test_splits(None, split_type, 0.7, 0.3, 0.05, [2], [], [])
    )
    _assert_partition(mfc, train_df, test_df)
    binaries = set(mfc.df.index[mfc.df["nelements"] == 2])
    assert binaries and binaries <= set(train_df.index)
    assert abs(len(test_df) / len(mfc.df) - 0.3) <= 0.05
    assert set(test_df[split_type]) == set(test_labels)
    assert set(test_labels).isdisjoint(train_labels)
    assert method == "greedy"


def test_train_test_splits_chemsys_defaults(load_test_data):
    """`default_train` and `default_test` chemical systems land in their sets; no test label is in train."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    default_train, default_test = ["Mg-O-Ti", "Ce-Fe-O"], ["O-Ti-Y", "Fe-O-Ti"]
    train_df, test_df, _, test_labels, _ = mfc._create_train_test_splits(
        None,
        "chemsys",
        0.7,
        0.3,
        fraction_tolerance=0.05,
        keep_n_elements_in_train=[],
        default_train=default_train,
        default_test=default_test,
    )
    _assert_partition(mfc, train_df, test_df)
    present = set(mfc.df["chemsys"])  # the subsample may lack some default labels
    assert present & set(default_train) and present & set(default_test)
    assert present & set(default_train) <= set(train_df["chemsys"]) - set(
        test_df["chemsys"]
    )
    assert present & set(default_test) <= set(test_df["chemsys"]) - set(
        train_df["chemsys"]
    )
    assert set(train_df["chemsys"]).isdisjoint(test_labels)
    assert abs(len(test_df) / len(mfc.df) - 0.3) <= 0.05


def test_train_test_splits_crystalsys_default_test(load_test_data):
    """A `default_test` crystal system goes to test, with no crystal system in both sets."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=1.0, always_include_n_elements=None)
    train_df, test_df, _, _, _ = mfc._create_train_test_splits(
        None,
        "crystalsys",
        0.7,
        0.3,
        fraction_tolerance=0.05,
        keep_n_elements_in_train=[],
        default_train=[],
        default_test=["tetragonal"],
    )
    _assert_partition(mfc, train_df, test_df)
    assert "tetragonal" in set(test_df["crystalsys"])
    assert set(train_df["crystalsys"]).isdisjoint(test_df["crystalsys"])
    assert abs(len(test_df) / len(mfc.df) - 0.3) <= 0.05


def test_train_validation_test_splits(load_test_data, tmp_path):
    """A train/validation/test split partitions the data, meets its fractions and writes its files."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=1.0, always_include_n_elements=None)
    train_df, val_df, test_df = mfc.create_train_validation_test_splits(
        "structureid",
        "crystalsys",
        0.6,
        0.2,
        0.2,
        fraction_tolerance=0.05,
        keep_n_elements_in_train=[],
        default_train=[],
        default_validation=[],
        default_test=["tetragonal"],
        output_dir=tmp_path,
    )
    _assert_partition(mfc, train_df, val_df, test_df)
    test_systems = set(mfc.df.loc[test_df.index, "crystalsys"])
    assert "tetragonal" in test_systems
    assert test_systems.isdisjoint(
        mfc.df.loc[train_df.index.union(val_df.index), "crystalsys"]
    )
    assert set(mfc.df.loc[val_df.index, "structureid"]).isdisjoint(
        mfc.df.loc[train_df.index, "structureid"]
    )
    assert abs(len(test_df) / len(mfc.df) - 0.2) <= 0.05
    assert abs(len(val_df) / (len(train_df) + len(val_df)) - 0.25) <= 0.05
    base = "mf.structureid-val_crystalsys-test_0.6-0.2-0.2"
    assert {p.name for p in tmp_path.iterdir()} == {
        f"{base}.{part}"
        for part in ("train.csv", "validation.csv", "test.csv", "summary.json", "json")
    }
    assert len(pd.read_csv(tmp_path / f"{base}.validation.csv")) == len(val_df)


def test_train_validation_test_splits_noval(load_test_data, tmp_path):
    """With `validation_fraction=0.0` no validation set is made or written."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=1.0, always_include_n_elements=None)
    train_df, val_df, test_df = mfc.create_train_validation_test_splits(
        "structureid",
        "crystalsys",
        0.8,
        0.0,
        0.2,
        fraction_tolerance=0.05,
        keep_n_elements_in_train=[],
        default_train=[],
        default_validation=[],
        default_test=["tetragonal"],
        output_dir=tmp_path,
    )
    assert val_df is None
    _assert_partition(mfc, train_df, test_df)
    assert not list(tmp_path.glob("*.validation.csv"))
    (summary_path,) = tmp_path.glob("*.summary.json")
    summary = json.loads(summary_path.read_text())
    assert summary["n_validation"] == 0
    assert summary["validation_set_labels"] == []


def test_default_validation_labels_go_to_validation(mf, tmp_path):
    """`default_validation` labels land in validation, never in train or test."""
    train_df, val_df, test_df = mf.create_train_validation_test_splits(
        "crystalsys",
        "index",
        **TVT,
        default_validation=["hexagonal"],
        output_dir=tmp_path,
    )
    _assert_partition(mf, train_df, val_df, test_df)
    hexagonal = set(mf.df.index[mf.df["crystalsys"] == "hexagonal"])
    assert hexagonal - set(test_df.index) <= set(val_df.index)
    assert "hexagonal" not in set(train_df["crystalsys"])
    (summary_path,) = tmp_path.glob("*.summary.json")
    summary = json.loads(summary_path.read_text())
    assert (
        "hexagonal"
        not in summary["validation_set_labels"] + summary["train_set_labels"]
    )


def test_validation_fraction_without_train_fraction(mf, tmp_path):
    """Train is the rest when only validation and test fractions are given."""
    mf.create_train_validation_test_splits(
        "index",
        "index",
        validation_fraction=0.1,
        test_fraction=0.2,
        output_dir=tmp_path,
    )
    (summary_path,) = tmp_path.glob("*.summary.json")
    summary = json.loads(summary_path.read_text())
    assert summary["create_train_validation_test_splits"][
        "train_fraction"
    ] == pytest.approx(0.7)


def test_create_nested_splits(load_test_data, tmp_path):
    """Leave-one-out nested crystal-system splits: one held-out system per fold, binaries in train.

    `fraction_upper_limit=0.8` drops no label here, so every crystal system of a non-binary is an
    outer fold.
    """
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    mfc.create_nested_splits(
        "crystalsys",
        n_outer_splits=0,
        n_inner_splits=0,
        fraction_upper_limit=0.8,
        keep_n_elements_in_train=2,
        min_train_test_factor=None,
        output_dir=tmp_path,
        verbose=True,
    )
    n_outer = len(set(mfc.df.loc[mfc.df["nelements"] != 2, "crystalsys"]))
    binaries = set(mfc.df.loc[mfc.df["nelements"] == 2, 0])
    assert (tmp_path / f"mf.crystalsys.summary.k{n_outer}.l0.0.5.csv").exists()
    for i in range(n_outer):
        train = pd.read_csv(tmp_path / f"mf.crystalsys.k{i}_outer.train.csv").iloc[:, 0]
        test = pd.read_csv(tmp_path / f"mf.crystalsys.k{i}_outer.test.csv").iloc[:, 0]
        assert len(train) + len(test) == len(mfc.df)
        assert binaries <= set(train)
        assert mfc.df.loc[mfc.df[0].isin(test), "crystalsys"].nunique() == 1


def test_nested_n_inner_splits_zero_is_leave_one_out_per_fold(mf, tmp_path):
    """`n_inner_splits=0` holds out one label per inner fold, in every outer fold.

    crystalsys has 7 labels; 3 outer folds leave 4, 5 and 5 inner labels, so a fold count
    carried over from fold k0 (4) would put two labels in one inner test set.
    """
    mf.create_nested_splits(
        "crystalsys", n_outer_splits=3, n_inner_splits=0, output_dir=tmp_path
    )
    for i in range(3):
        outer_train = pd.read_csv(tmp_path / f"mf.crystalsys.k{i}_outer.train.csv")
        inner_tests = sorted(
            tmp_path.glob(f"mf.crystalsys.k{i}_outer.l*_inner.test.csv")
        )
        assert len(inner_tests) == outer_train["crystalsys"].nunique()
        for path in inner_tests:
            assert pd.read_csv(path)["crystalsys"].nunique() == 1
    assert (tmp_path / "mf.crystalsys.summary.k3.l0.1.0.csv").exists()


def test_nested_random_inner_strategy(mf, tmp_path):
    """`inner_equals_outer_split_strategy=False` splits each outer train set at random."""
    mf.create_nested_splits(
        "crystalsys",
        n_outer_splits=3,
        n_inner_splits=2,
        inner_equals_outer_split_strategy=False,
        output_dir=tmp_path,
    )
    for i in range(3):
        outer_train = pd.read_csv(
            tmp_path / f"mf.crystalsys.k{i}_outer.train.csv"
        ).iloc[:, 0]
        for j in range(2):
            inner = [
                pd.read_csv(
                    tmp_path / f"mf.crystalsys.k{i}_outer.l{j}_inner.{part}.csv"
                ).iloc[:, 0]
                for part in ("train", "test")
            ]
            assert len(inner[1]) > 0
            assert sorted(pd.concat(inner)) == sorted(outer_train)


def test_nested_keep_n_elements_with_fraction_limit(mf, tmp_path):
    """A fraction limit dropping labels held only by kept materials does not raise."""
    mf.create_nested_splits(
        "chemsys",
        n_outer_splits=3,
        n_inner_splits=2,
        keep_n_elements_in_train=2,
        fraction_lower_limit=0.01,
        output_dir=tmp_path,
    )
    assert (tmp_path / "mf.chemsys.json").exists()


def test_nested_summary_holds_plain_labels(mf, tmp_path):
    """The nested summary CSV lists labels as plain strings, not numpy reprs (`np.str_('cubic')`)."""
    mf.create_nested_splits(
        "crystalsys", n_outer_splits=3, n_inner_splits=2, output_dir=tmp_path
    )
    summary = pd.read_csv(tmp_path / "mf.crystalsys.summary.k3.l2.1.0.csv")
    assert not summary["test"].str.contains("np.").any()
    assert summary["test"].str.startswith("['").all()


def test_nested_min_train_test_factor(mf, tmp_path):
    """Folds with a train set below `min_train_test_factor` times the test set warn and write no files.

    The warning points at the caller of `create_nested_splits`.
    """
    with pytest.warns(UserWarning, match="smaller than test set size") as caught:
        mf.create_nested_splits(
            "sgnum",
            n_outer_splits=5,
            n_inner_splits=3,
            min_train_test_factor=2.0,
            output_dir=tmp_path,
        )
    assert {
        w.filename for w in caught if "smaller than test set size" in str(w.message)
    } == {__file__}
    summary = pd.read_csv(tmp_path / "mf.sgnum.summary.k5.l3.1.0.csv")
    failed = summary["comment"].str.startswith("split check failed")
    assert failed.any() and not failed.all()
    for row in summary.itertuples():
        name = f"mf.sgnum.k{row.n}_outer" + (f".l{row.l}_inner" if row.l >= 0 else "")
        assert (tmp_path / f"{name}.train.csv").exists() != row.comment.startswith(
            "split check failed"
        )
        if not row.comment.startswith("split check failed"):
            assert row.ntrain >= 2.0 * row.ntest
        else:
            assert row.ntrain < 2.0 * row.ntest


def test_nested_element_splits_reproducible_from_json(load_test_data, tmp_path):
    """Nested element splits (outer and inner label folds) are reproduced by `from_json` on their JSON."""
    cifs, data = load_test_data
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    mf = MatFold(data, cifs, return_frac=0.5, seed=3)
    mf.create_nested_splits(
        "elements",
        n_outer_splits=3,
        n_inner_splits=2,
        fraction_upper_limit=0.3,
        keep_n_elements_in_train=2,
        output_dir=first,
    )
    MatFold.from_json(data, cifs, first / "mf.elements.json", output_dir=second)
    csvs = _split_files(first, ".csv")
    assert len(csvs) == 3 * (1 + 2) * 2 + 1
    assert csvs == _split_files(second, ".csv")
    for i in range(3):
        test = pd.read_csv(first / f"mf.elements.k{i}_outer.test.csv").iloc[:, 0]
        for j in range(2):
            inner_test = pd.read_csv(
                first / f"mf.elements.k{i}_outer.l{j}_inner.test.csv"
            ).iloc[:, 0]
            assert set(inner_test).isdisjoint(test)


@pytest.mark.parametrize(
    "method",
    [
        "__init__",
        "create_train_validation_test_splits",
        "create_nested_splits",
        "create_loo_split",
    ],
)
def test_serialized_parameters_match_signature(mf, tmp_path, method):
    """The JSON stores every parameter of the method, in signature order, so `from_json` can call it."""
    if method == "__init__":
        serialized = mf.serialized["__init__"]
        skipped = {"self", "df", "bulk_dict"}
    else:
        {
            "create_train_validation_test_splits": lambda: (
                mf.create_train_validation_test_splits(
                    "index", "crystalsys", **TVT, output_dir=tmp_path
                )
            ),
            "create_nested_splits": lambda: mf.create_nested_splits(
                "crystalsys", n_outer_splits=2, n_inner_splits=0, output_dir=tmp_path
            ),
            "create_loo_split": lambda: mf.create_loo_split(
                "elements", "Fe", output_dir=tmp_path
            ),
        }[method]()
        (json_path,) = _split_jsons(tmp_path)
        written = json.loads(json_path.read_text())
        assert written["split_function_called"] == method
        serialized = written["split_parameters"]
        skipped = {"self"}
    parameters = [
        p
        for p in inspect.signature(getattr(MatFold, method)).parameters
        if p not in skipped
    ]
    assert list(serialized) == parameters


def test_output_dir_holding_csv_in_its_name(mf, tmp_path):
    """An output directory whose name holds ".csv" is used as is."""
    out_dir = tmp_path / "splits.csv.d"
    out_dir.mkdir()
    mf.create_train_validation_test_splits(
        "index", "crystalsys", **TVT, output_dir=out_dir
    )
    mf.create_loo_split("elements", "Fe", output_dir=out_dir)
    mf.create_nested_splits(
        "crystalsys", n_outer_splits=2, n_inner_splits=0, output_dir=out_dir
    )
    names = {p.name for p in out_dir.iterdir()}
    assert "mf.index-val_crystalsys-test_0.6-0.2-0.2.train.csv" in names
    assert "mf.elements.loo.Fe.test.csv" in names
    assert "mf.crystalsys.k1_outer.l0_inner.train.csv" in names
    assert [p.name for p in tmp_path.iterdir()] == ["splits.csv.d"]


def test_single_default_label_string(mf, tmp_path):
    """A single `default_test` label given as a string acts like a one-label list."""
    as_str = mf.create_train_validation_test_splits(
        "index", "crystalsys", **TVT, default_test="tetragonal", output_dir=tmp_path
    )
    as_list = mf.create_train_validation_test_splits(
        "index", "crystalsys", **TVT, default_test=["tetragonal"], output_dir=tmp_path
    )
    for df_str, df_list in zip(as_str, as_list):
        assert list(df_str.index) == list(df_list.index)


def test_nested_upper_limit_below_lower_limit_raises(mf, tmp_path):
    """`fraction_upper_limit` below `fraction_lower_limit` raises before any file is written."""
    with pytest.raises(
        ValueError, match="`fraction_upper_limit` .* greater than or equal"
    ):
        mf.create_nested_splits(
            "crystalsys",
            n_outer_splits=2,
            fraction_upper_limit=0.1,
            fraction_lower_limit=0.2,
            output_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_duplicate_df_index_raises(load_test_data):
    """A `df` with a duplicate index raises a clear `ValueError`."""
    cifs, data = load_test_data
    duplicated = data.copy()
    duplicated.index = [0] * len(duplicated)
    with pytest.raises(ValueError, match="duplicate values"):
        MatFold(duplicated, cifs)


@pytest.mark.parametrize("column", ["elements", "structureid"])
def test_df_column_named_like_label_column_raises(load_test_data, column):
    """A `df` column named like a split label column raises instead of being overwritten."""
    cifs, data = load_test_data
    clashing = data.rename(columns={1: column})
    with pytest.raises(ValueError, match=f"split label columns, \\['{column}'\\]"):
        MatFold(clashing, cifs)


def test_empty_df_raises(load_test_data):
    """An empty `df`, or a `return_frac` that selects no structure, raises a clear `ValueError`."""
    cifs, data = load_test_data
    with pytest.raises(ValueError, match="`df` is empty"):
        MatFold(data.iloc[:0], cifs)
    with pytest.raises(ValueError, match="selects no structures"):
        MatFold(data, cifs, return_frac=1e-4)


def test_nested_index_split_with_lower_limit(mf, tmp_path):
    """A nested `index` split with a lower limit below every row's fraction runs."""
    mf.create_nested_splits(
        "index",
        n_outer_splits=2,
        n_inner_splits=2,
        fraction_lower_limit=1e-5,
        output_dir=tmp_path,
    )
    assert (tmp_path / "mf.index.json").exists()


def test_create_loo_split(load_test_data, tmp_path):
    """A leave-one-out split on Fe: every material holding Fe is in test, all others in train."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    train_df, test_df = mfc.create_loo_split(
        "elements",
        "Fe",
        keep_n_elements_in_train=None,
        output_dir=tmp_path,
        verbose=True,
    )
    _assert_partition(mfc, train_df, test_df)
    holds_fe = mfc.df["elements"].map(lambda elements: "Fe" in elements)
    assert set(test_df.index) == set(mfc.df.index[holds_fe])
    assert {p.name for p in tmp_path.iterdir()} == {
        "mf.elements.loo.Fe.train.csv",
        "mf.elements.loo.Fe.test.csv",
        "mf.elements.loo.Fe.json",
        "mf.elements.summary.loo.Fe.0.5.csv",
    }


def test_loo_label_with_slash(load_test_data, tmp_path):
    """A LOO label holding "/" (point group 2/m) is written under "2_m" and reproduced."""
    cifs, data = load_test_data
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    MatFold(data, cifs).create_loo_split("pointgroup", "2/m", output_dir=first)
    assert set(_split_files(first, "")) == {
        "mf.pointgroup.loo.2_m.json",
        "mf.pointgroup.loo.2_m.train.csv",
        "mf.pointgroup.loo.2_m.test.csv",
        "mf.pointgroup.summary.loo.2_m.1.0.csv",
    }
    MatFold.from_json(
        data, cifs, first / "mf.pointgroup.loo.2_m.json", output_dir=second
    )
    assert _split_files(first, ".csv") == _split_files(second, ".csv")


def test_loo_integer_index_label(mf, tmp_path):
    """`create_loo_split("index", <int>)` holds out that one row."""
    label = int(mf.df.index[7])
    train_df, test_df = mf.create_loo_split("index", label, output_dir=tmp_path)
    assert list(test_df.index) == [label]
    assert len(train_df) == len(mf.df) - 1
    assert (tmp_path / f"mf.index.loo.{label}.json").exists()


# --- Reproducibility ---

REPRO_SPLITS = [
    {"split_type_validation": "index", "split_type_test": "chemsys"},
    {"split_type_validation": "structureid", "split_type_test": "sgnum"},
]


def _repro_split(mf, out_dir, split_kwargs):
    """Make one train/validation/test split with fixed fractions into `out_dir`."""
    return mf.create_train_validation_test_splits(
        **split_kwargs,
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        output_dir=str(out_dir),
    )


def _split_files(out_dir, suffix):
    """Map file name to bytes for every file in `out_dir` ending in `suffix`."""
    return {
        name: (out_dir / name).read_bytes()
        for name in sorted(os.listdir(out_dir))
        if name.endswith(suffix)
    }


def _split_jsons(out_dir):
    """Return the split JSONs (not the summaries) in `out_dir`."""
    return [
        p
        for p in sorted(out_dir.glob("*.json"))
        if not p.name.endswith(".summary.json")
    ]


def _raising_split(mf, out_dir):
    """Make a split that raises after the label search has started (unreachable `n_test_min`)."""
    with pytest.raises(ValueError):
        mf.create_train_validation_test_splits(
            "index",
            "crystalsys",
            0.6,
            0.2,
            0.2,
            n_test_min=1000,
            write_base_str="raises",
            output_dir=str(out_dir),
        )


def test_sequential_splits_reproducible_from_json(load_test_data, tmp_path):
    """Each of two sequential splits on one instance is reproduced by `from_json` on its JSON."""
    cifs, data = load_test_data
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    mf = MatFold(data, cifs)
    for split_kwargs in REPRO_SPLITS:
        _repro_split(mf, first, split_kwargs)
    for json_name in _split_files(first, ".json"):
        if not json_name.endswith(".summary.json"):
            MatFold.from_json(
                data, cifs, str(first / json_name), output_dir=str(second)
            )
    assert len(_split_files(first, ".csv")) == 6
    assert _split_files(first, ".csv") == _split_files(second, ".csv")


def test_raising_call_does_not_change_later_split(load_test_data, tmp_path):
    """A split call that raises does not change the split made after it."""
    cifs, data = load_test_data
    clean, after_raise = tmp_path / "clean", tmp_path / "after_raise"
    clean.mkdir()
    after_raise.mkdir()
    _repro_split(MatFold(data, cifs), clean, REPRO_SPLITS[0])
    mf = MatFold(data, cifs)
    _raising_split(mf, after_raise)
    _repro_split(mf, after_raise, REPRO_SPLITS[0])
    assert _split_files(clean, ".csv") == _split_files(after_raise, ".csv")


def test_raising_calls_write_no_json(mf, tmp_path):
    """A split call that raises writes no JSON and leaves `serialized` unchanged."""
    before = json.dumps(mf.serialized, sort_keys=True, default=str)
    with pytest.raises(ValueError):
        mf.create_train_validation_test_splits(
            "index", "crystalsys", **TVT, n_test_min=1000, output_dir=tmp_path
        )
    with pytest.raises(ValueError):
        mf.create_nested_splits("crystalsys", n_outer_splits=50, output_dir=tmp_path)
    with pytest.raises(ValueError):
        mf.create_loo_split("elements", "Xx", output_dir=tmp_path)
    assert _split_jsons(tmp_path) == []
    assert json.dumps(mf.serialized, sort_keys=True, default=str) == before


def test_raising_call_keeps_earlier_json(load_test_data, tmp_path):
    """A raising call with the same file name leaves the JSON of an earlier successful split."""
    cifs, data = load_test_data
    mf = MatFold(data, cifs)
    mf.create_train_validation_test_splits(
        "index", "crystalsys", **TVT, output_dir=tmp_path
    )
    (json_path,) = _split_jsons(tmp_path)
    written = json_path.read_bytes()
    with pytest.raises(ValueError):
        mf.create_train_validation_test_splits(
            "index", "crystalsys", **TVT, n_test_min=1000, output_dir=tmp_path
        )
    assert json_path.read_bytes() == written
    assert mf.serialized["split_parameters"]["n_test_min"] == 1


def test_path_and_numpy_parameters_serialize(load_test_data, tmp_path):
    """A `Path` output dir and numpy integers give a valid JSON that reproduces the split."""
    cifs, data = load_test_data
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    mf = MatFold(data, cifs, seed=np.int64(1))
    mf.create_train_validation_test_splits(
        "index", "crystalsys", **TVT, n_test_min=np.int64(2), output_dir=first
    )
    (json_path,) = _split_jsons(first)
    serialized = json.loads(json_path.read_text())
    assert serialized["__init__"]["seed"] == 1
    assert serialized["split_parameters"]["n_test_min"] == 2
    assert serialized["split_parameters"]["output_dir"] == str(first)
    MatFold.from_json(data, cifs, json_path, output_dir=second)
    assert _split_files(first, ".csv") == _split_files(second, ".csv")


@pytest.mark.filterwarnings("ignore:`default_train` labels")
def test_unserializable_parameter_raises_before_writing(mf, tmp_path):
    """A parameter JSON cannot hold raises before any file is written (no truncated JSON)."""
    with pytest.raises(TypeError):
        mf.create_train_validation_test_splits(
            "index", "crystalsys", **TVT, default_train=[object()], output_dir=tmp_path
        )
    assert _split_files(tmp_path, "") == {}


def test_cols_to_keep_not_mutated_nor_duplicated(load_test_data, tmp_path):
    """`keep_splitlabel_cols` copies `cols_to_keep`; `from_json` gives no duplicate columns."""
    cifs, data = load_test_data
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    cols_to_keep = [0, 1, "elements"]
    mf = MatFold(data, cifs, cols_to_keep=cols_to_keep, keep_splitlabel_cols=True)
    assert cols_to_keep == [0, 1, "elements"]
    assert mf.cols_to_keep == [
        0,
        1,
        "elements",
        *(c for c in LABEL_COLUMNS if c != "elements"),
    ]
    mf.create_train_validation_test_splits(
        "index", "crystalsys", **TVT, output_dir=first
    )
    (json_path,) = _split_jsons(first)
    assert json.loads(json_path.read_text())["__init__"]["cols_to_keep"] == [
        0,
        1,
        "elements",
    ]
    mf_json = MatFold.from_json(data, cifs, json_path, output_dir=second)
    assert mf_json.cols_to_keep == mf.cols_to_keep
    assert _split_files(first, ".csv") == _split_files(second, ".csv")


def test_global_rng_draws_do_not_change_splits(load_test_data, tmp_path):
    """Drawing from the global `random` and `np.random` streams between splits does not change them."""
    import random

    import numpy as np

    cifs, data = load_test_data
    clean, drawn = tmp_path / "clean", tmp_path / "drawn"
    clean.mkdir()
    drawn.mkdir()
    mf = MatFold(data, cifs)
    for split_kwargs in REPRO_SPLITS:
        _repro_split(mf, clean, split_kwargs)
    mf = MatFold(data, cifs)
    for split_kwargs in REPRO_SPLITS:
        random.random()
        np.random.rand(3)
        _repro_split(mf, drawn, split_kwargs)
    assert _split_files(clean, ".csv") == _split_files(drawn, ".csv")


def test_global_rng_state_untouched(load_test_data, tmp_path):
    """Constructing a `MatFold` (with subsampling) and splitting leaves the global RNG states unchanged."""
    import random

    import numpy as np

    cifs, data = load_test_data
    random.seed(1234)
    np.random.seed(1234)
    py_state = random.getstate()
    np_state = np.random.get_state()
    mf = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=[2], seed=7)
    _repro_split(mf, tmp_path, REPRO_SPLITS[0])
    assert random.getstate() == py_state
    np_state_after = np.random.get_state()
    assert np_state_after[0] == np_state[0]
    assert np.array_equal(np_state_after[1], np_state[1])
    assert np_state_after[2:] == np_state[2:]


def test_subsampling_reproducible(load_test_data):
    """The `return_frac` subsample depends only on `seed`."""
    cifs, data = load_test_data
    first = MatFold(data, cifs, return_frac=0.5, seed=3)
    second = MatFold(data, cifs, return_frac=0.5, seed=3)
    other_seed = MatFold(data, cifs, return_frac=0.5, seed=4)
    assert list(first.df.index) == list(second.df.index)
    assert list(first.df.index) != list(other_seed.df.index)


def _write_json(load_test_data, out_dir):
    """Write one split and return the path of its JSON and the loaded JSON."""
    cifs, data = load_test_data
    _repro_split(MatFold(data, cifs), out_dir, REPRO_SPLITS[0])
    (json_name,) = [
        n for n in _split_files(out_dir, ".json") if not n.endswith(".summary.json")
    ]
    with open(out_dir / json_name) as f:
        return out_dir / json_name, json.load(f)


def _from_json_warnings(load_test_data, json_path, serialized, enforce_checksums=True):
    """Write `serialized` to `json_path`, run `from_json` and return its warning messages."""
    import warnings

    cifs, data = load_test_data
    with open(json_path, "w") as f:
        json.dump(serialized, f)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MatFold.from_json(
            data,
            cifs,
            str(json_path),
            create_splits=False,
            enforce_checksums=enforce_checksums,
        )
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_json_records_library_versions(load_test_data, tmp_path):
    """The JSON records the MatFold version, and the installed library versions under one key."""
    from importlib.metadata import version

    from MatFold import __version__

    _, serialized = _write_json(load_test_data, tmp_path)
    assert serialized["MatFold"] == f"v{__version__}"
    assert serialized["library_versions"] == {
        library: version(library)
        for library in ("pymatgen", "pymatgen-core", "spglib", "numpy")
    }
    assert not {"pymatgen", "spglib", "numpy"} & set(serialized)


def test_json_records_split_changing_constants(load_test_data, tmp_path, monkeypatch):
    """The JSON records the `SYMPREC` used at construction and `GREEDY_FILL_ATTEMPTS` at split time.

    `GREEDY_FILL_ATTEMPTS` goes only into train/validation/test JSONs, also when a nested or
    leave-one-out split follows one on the same instance.
    """
    import MatFold.data as data_module
    import MatFold.labels as labels_module

    cifs, data = load_test_data
    monkeypatch.setattr(data_module, "SYMPREC", 0.05)
    mf = MatFold(data, cifs)
    monkeypatch.setattr(data_module, "SYMPREC", 0.2)
    monkeypatch.setattr(labels_module, "GREEDY_FILL_ATTEMPTS", 7)
    mf.create_train_validation_test_splits(
        "index", "crystalsys", **TVT, output_dir=tmp_path
    )
    mf.create_loo_split("elements", "Fe", output_dir=tmp_path)
    mf.create_nested_splits(
        "crystalsys", n_outer_splits=2, n_inner_splits=2, output_dir=tmp_path
    )
    loaded = [json.loads(p.read_text()) for p in _split_jsons(tmp_path)]
    serialized = {s["split_function_called"]: s for s in loaded}
    assert set(serialized) == {
        "create_train_validation_test_splits",
        "create_loo_split",
        "create_nested_splits",
    }
    assert all(s["symprec"] == 0.05 for s in serialized.values())
    assert (
        serialized["create_train_validation_test_splits"]["greedy_fill_attempts"] == 7
    )
    assert "greedy_fill_attempts" not in serialized["create_loo_split"]
    assert "greedy_fill_attempts" not in serialized["create_nested_splits"]


def test_from_json_warns_on_symprec_mismatch(load_test_data, tmp_path):
    """`from_json` warns when the JSON's `symprec` differs from `MatFold.data.SYMPREC`."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    serialized["symprec"] = 0.01
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert any("symprec 0.01" in m and "SYMPREC` is 0.1" in m for m in messages)


def test_from_json_warns_on_greedy_fill_attempts_mismatch(load_test_data, tmp_path):
    """`from_json` warns when a train/validation/test JSON's `greedy_fill_attempts` differs."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    serialized["greedy_fill_attempts"] = 3
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert any(
        "greedy_fill_attempts 3" in m and "GREEDY_FILL_ATTEMPTS` is 50" in m
        for m in messages
    )


@pytest.mark.parametrize("method", ["loo", "nested"])
def test_from_json_no_greedy_fill_warning_for_nested_or_loo(
    load_test_data, tmp_path, method
):
    """Nested and leave-one-out splits use no greedy fill, so their JSONs get no such warning."""
    cifs, data = load_test_data
    mf = MatFold(data, cifs)
    if method == "loo":
        mf.create_loo_split("elements", "Fe", output_dir=tmp_path)
    else:
        mf.create_nested_splits(
            "crystalsys", n_outer_splits=2, n_inner_splits=2, output_dir=tmp_path
        )
    (json_path,) = _split_jsons(tmp_path)
    serialized = json.loads(json_path.read_text())
    serialized["greedy_fill_attempts"] = 3
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert not [m for m in messages if "greedy_fill_attempts" in m]


def test_from_json_no_warning_without_recorded_constants(load_test_data, tmp_path):
    """A JSON without `symprec` and `greedy_fill_attempts` gives no warning about them."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    del serialized["symprec"], serialized["greedy_fill_attempts"]
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert not [m for m in messages if "symprec" in m or "greedy_fill" in m]


def test_from_json_no_warning_for_current_json(load_test_data, tmp_path):
    """A JSON written by the installed versions loads without MatFold warnings."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert not [m for m in messages if "MatFold" in m]


@pytest.mark.parametrize(
    "library, effect",
    [
        ("pymatgen", "Symmetry labels"),
        ("pymatgen-core", "Symmetry labels"),
        ("spglib", "Symmetry labels"),
        ("numpy", "Random draws"),
    ],
)
def test_from_json_warns_on_library_version_mismatch(
    load_test_data, tmp_path, library, effect
):
    """`from_json` warns when a recorded library version differs from the installed one."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    serialized["library_versions"][library] = "0.0.1"
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert any(f"{library} 0.0.1" in m and effect in m for m in messages)


def test_from_json_warns_on_pre_v2_json(load_test_data, tmp_path):
    """`from_json` warns on a JSON written before v2.0.0 (no library versions recorded)."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    serialized["MatFold"] = "v1.3.3"
    del serialized["library_versions"]
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert any("v1.3.3" in m and "2.0.0" in m for m in messages)


def test_from_json_bulk_dict_checksum_error_names_v2_change(load_test_data, tmp_path):
    """A pre-v2.0.0 JSON fails the `bulk_dict` check with a message naming the checksum change."""
    import hashlib

    cifs, data = load_test_data
    json_path, serialized = _write_json(load_test_data, tmp_path)
    serialized["MatFold"] = "v1.3.3"
    del serialized["library_versions"]
    old = hashlib.md5()  # the checksum formula before v2.0.0: keys without a separator
    for key in sorted(cifs):
        old.update(key.encode("utf-8"))
    serialized["data_checksums"][1] = int(old.hexdigest(), 16)
    with open(json_path, "w") as f:
        json.dump(serialized, f)
    with pytest.warns(UserWarning, match="before v2.0.0"):
        with pytest.raises(
            ValueError,
            match="v2.0.0 changed the `bulk_dict` checksum.*enforce_checksums=False",
        ):
            MatFold.from_json(data, cifs, str(json_path), create_splits=False)
    with pytest.warns(UserWarning, match="before v2.0.0"):
        MatFold.from_json(
            data, cifs, str(json_path), create_splits=False, enforce_checksums=False
        )


def test_from_json_df_checksum_error_hints_round_trip(load_test_data, tmp_path):
    """A `df` checksum mismatch suggests reading CSVs with `float_precision="round_trip"`."""
    cifs, data = load_test_data
    json_path, serialized = _write_json(load_test_data, tmp_path)
    changed = data.copy()
    changed.iloc[0, 2] = changed.iloc[0, 2] + 1e-12
    with pytest.raises(ValueError, match='float_precision="round_trip"'):
        MatFold.from_json(changed, cifs, str(json_path), create_splits=False)


def test_from_json_warns_without_checksums(load_test_data, tmp_path):
    """`from_json` warns (instead of failing) on a JSON without `data_checksums`."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    del serialized["data_checksums"]
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert any("data_checksums" in m for m in messages)


def test_from_json_no_checksum_warning_when_not_enforced(load_test_data, tmp_path):
    """`from_json` with `enforce_checksums=False` does not warn about missing `data_checksums`."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    del serialized["data_checksums"]
    messages = _from_json_warnings(
        load_test_data, json_path, serialized, enforce_checksums=False
    )
    assert not [m for m in messages if "data_checksums" in m]


def test_from_json_does_not_rewrite_source_json(load_test_data, tmp_path):
    """`from_json` regenerates into the JSON's own directory without changing the JSON."""
    cifs, data = load_test_data
    MatFold(data, cifs).create_train_validation_test_splits(
        "index", "crystalsys", **TVT, output_dir=tmp_path
    )
    (json_path,) = _split_jsons(tmp_path)
    serialized = json.loads(json_path.read_text())
    serialized["library_versions"]["pymatgen"] = "0.0.1"
    json_path.write_text(json.dumps(serialized, indent=4))
    written = json_path.read_bytes()
    csvs = _split_files(tmp_path, ".csv")
    for enforce_checksums in (True, False):
        with pytest.warns(UserWarning, match="pymatgen 0.0.1"):
            mf = MatFold.from_json(
                data, cifs, json_path, enforce_checksums=enforce_checksums
            )
        assert json_path.read_bytes() == written
    assert _split_files(tmp_path, ".csv") == csvs
    # The instance writes JSONs again for its own later splits.
    mf.create_loo_split("elements", "Fe", output_dir=tmp_path)
    assert (tmp_path / "mf.elements.loo.Fe.json").exists()


# --- End-to-end regression ---

E2E_TVT_SPLITS = [
    ("index", "index", {}),
    ("chemsys", "chemsys", {}),
    ("sgnum", "sgnum", {}),
    ("elements", "elements", {"keep_n_elements_in_train": 2}),
    (
        "elements",
        "periodictablerows",
        {"train_fraction": 0.65, "validation_fraction": 0.2, "test_fraction": 0.15},
    ),
]
ELEMENT_SPLIT_TYPES = ("elements", "periodictablerows", "periodictablegroups")


def _e2e_leaks(mf, split_type, keep_n, train_df, held_out_df_labels):
    """Return the index of each row of `train_df` holding a held-out label, apart from `keep_n` materials."""
    keep_n = [keep_n] if isinstance(keep_n, int) else keep_n or []
    rows = mf.df.loc[train_df.index]
    return [
        index
        for index, row in rows.iterrows()
        if set(row[split_type]) & set(held_out_df_labels)
        and row["nelements"] not in keep_n
    ]


def _e2e_tvt(mf, out_dir, split_type_validation, split_type_test, kwargs):
    """Make one train/validation/test split and return its leak problems (materials kept by `keep_n` excepted)."""
    fractions = {
        "train_fraction": 0.6,
        "validation_fraction": 0.2,
        "test_fraction": 0.2,
    }
    fractions.update(kwargs)
    train_df, val_df, _ = mf.create_train_validation_test_splits(
        split_type_validation, split_type_test, **fractions, output_dir=str(out_dir)
    )
    (summary_path,) = [
        p
        for p in out_dir.glob("*.summary.json")
        if p.name.startswith(f"mf.{split_type_validation}-val_{split_type_test}-test_")
    ]
    with open(summary_path) as f:
        summary = json.load(f)
    keep_n = kwargs.get("keep_n_elements_in_train")
    problems = []
    if split_type_test in ELEMENT_SPLIT_TYPES:
        leaked = _e2e_leaks(
            mf,
            split_type_test,
            keep_n,
            pd.concat([train_df, val_df]),
            summary["test_set_labels"],
        )
        if leaked:
            problems.append(
                f"{out_dir.name}/{summary_path.name}: {len(leaked)} train/val rows hold a test label"
            )
    if split_type_validation in ELEMENT_SPLIT_TYPES:
        leaked = _e2e_leaks(
            mf,
            split_type_validation,
            keep_n,
            train_df,
            summary["validation_set_labels"],
        )
        if leaked:
            problems.append(
                f"{out_dir.name}/{summary_path.name}: {len(leaked)} train rows hold a validation label"
            )
    return problems


def _e2e_from_json_problems(data, cifs, first, second):
    """Rerun every split JSON in `first` with `from_json` into `second`; return the CSV mismatches."""
    for json_name in _split_files(first, ".json"):
        if not json_name.endswith(".summary.json"):
            MatFold.from_json(
                data, cifs, str(first / json_name), output_dir=str(second)
            )
    original, rerun = _split_files(first, ".csv"), _split_files(second, ".csv")
    assert set(original) == set(rerun)
    return [
        f"{first.name}/{name} differs after from_json"
        for name in original
        if original[name] != rerun[name]
    ]


def test_end_to_end_regression(load_test_data, tmp_path):
    """One instance makes many splits (and a failing call); each JSON reproduces its CSVs and no split leaks.

    Runs `create_train_validation_test_splits` for single- and multi-label split types, a nested
    and a leave-one-out split on the repo data, plus an element split on the small element data.
    Every check is collected first, so a failure lists all broken splits.
    """
    cifs, data = load_test_data
    first, second = tmp_path / "first", tmp_path / "second"
    for d in (first, second):
        d.mkdir()
    problems = []

    mf = MatFold(data, cifs)
    for i, (split_type_validation, split_type_test, kwargs) in enumerate(
        E2E_TVT_SPLITS
    ):
        if i == 2:
            _raising_split(mf, first)  # writes no JSON, so `from_json` below skips it
        problems += _e2e_tvt(mf, first, split_type_validation, split_type_test, kwargs)
    mf.create_nested_splits(
        "crystalsys",
        n_outer_splits=3,
        n_inner_splits=2,
        keep_n_elements_in_train=2,
        output_dir=str(first),
    )
    loo_train_df, _ = mf.create_loo_split(
        "elements", "Fe", keep_n_elements_in_train=2, output_dir=str(first)
    )
    if _e2e_leaks(mf, "elements", 2, loo_train_df, ["Fe"]):
        problems.append("LOO Fe: train rows hold Fe")
    problems += _e2e_from_json_problems(data, cifs, first, second)

    with open(TEST_DIR / "test_elements.json") as fp:
        small_cifs = json.load(fp)
    small_data = pd.read_csv(TEST_DIR / "test_elements.csv", header=0)
    small_first, small_second = tmp_path / "small_first", tmp_path / "small_second"
    small_first.mkdir()
    small_second.mkdir()
    problems += _e2e_tvt(
        MatFold(small_data, small_cifs), small_first, "elements", "elements", {}
    )
    problems += _e2e_from_json_problems(
        small_data, small_cifs, small_first, small_second
    )

    # 5 splits x 3 CSVs; 3 outer x (1 + 2 inner) x train/test + summary; LOO train/test + summary
    assert len(_split_files(first, ".csv")) == 5 * 3 + (3 * 3 * 2 + 1) + (2 + 1)
    assert not problems, "\n".join(problems)
