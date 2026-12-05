"""Tests for the test-label selection of `create_train_validation_test_splits`.

The labels are chosen by a seeded greedy random fill, with a budgeted combination search as
fallback. No train/validation material may contain a held-out label, except those kept in
train by `keep_n_elements_in_train`.
"""

import json

import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from MatFold import MatFold

TEST_DIR = "test/"
FRACTIONS = {"train_fraction": 0.6, "validation_fraction": 0.2, "test_fraction": 0.2}
TOLERANCE = 0.05

METALS = [
    "Li", "Na", "K", "Mg", "Ca", "Sr", "Ba", "Sc", "Y", "Ti", "Zr", "Hf",
    "V", "Nb", "Ta", "Cr", "Mo", "W", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
]
COORDS = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0]]


def _structure_dict(species):
    """Return the pymatgen dict of a small cubic cell holding `species`."""
    return Structure(Lattice.cubic(4.0), species, COORDS[: len(species)]).as_dict()


@pytest.fixture(scope="module")
def oxide_data():
    """Synthetic data where O is in a third of the materials, beside metal binaries and ternaries.

    Each metal M has 2 rows of M, 3 of MO, 2 of a binary and 2 of a ternary with its
    neighbours in `METALS` (216 rows). The frequent O made the pre-v2.0.0 code put
    materials holding a test element in train, and its test set came out too large.
    """
    bulk, rows = {}, []

    def add(name, species, n_rows):
        bulk[name] = _structure_dict(species)
        rows.extend(f"{name}:{k}" for k in range(n_rows))

    for i, metal in enumerate(METALS):
        second, third = METALS[(i + 1) % len(METALS)], METALS[(i + 2) % len(METALS)]
        add(metal, [metal], 2)
        add(f"{metal}O", [metal, "O"], 3)
        add(f"{metal}{second}", [metal, second], 2)
        add(f"{metal}{second}{third}", [metal, second, third], 2)
    return pd.DataFrame({"id": rows}), bulk


@pytest.fixture(scope="module")
def repo_data():
    """The repository's 1670-row test data set."""
    with open(TEST_DIR + "test.json") as fp:
        cifs = json.load(fp)
    return pd.read_csv(TEST_DIR + "test.csv", header=None), cifs


@pytest.fixture(scope="module")
def repo_mf(repo_data):
    """A `MatFold` instance on the repository's test data."""
    return MatFold(*repo_data)


def _split(mf, out_dir, split_type, **kwargs):
    """Split with `split_type` for validation and test; return the dfs and the summary."""
    train_df, val_df, test_df = mf.create_train_validation_test_splits(
        split_type, split_type, **FRACTIONS, fraction_tolerance=TOLERANCE,
        output_dir=str(out_dir), **kwargs,
    )
    (summary_path,) = out_dir.glob("*.summary.json")
    with open(summary_path) as f:
        summary = json.load(f)
    summary_path.unlink()
    return train_df, val_df, test_df, summary


def _labels(mf, df, split_type):
    """Return the set of `split_type` labels of every row of `df`, looked up in `mf.df`."""
    return [
        set(v) if isinstance(v, list) else {v} for v in mf.df.loc[df.index, split_type]
    ]


def _leaked(mf, df, split_type, held_out, keep_n=()):
    """Count rows of `df` holding a label of `held_out`, apart from `keep_n` materials."""
    nelements = mf.df.loc[df.index, "nelements"]
    return sum(
        1
        for labels, n in zip(_labels(mf, df, split_type), nelements)
        if labels & set(held_out) and n not in keep_n
    )


@pytest.mark.parametrize("seed", range(5))
def test_oxides_no_leak_and_fractions(oxide_data, tmp_path, seed):
    """Frequent O: no train/val material holds a test element, and the fractions are met."""
    df, bulk = oxide_data
    mf = MatFold(df, bulk, seed=seed)
    train_df, val_df, test_df, summary = _split(mf, tmp_path, "elements")
    test_labels = summary["test_set_labels"]
    assert _leaked(mf, pd.concat([train_df, val_df]), "elements", test_labels) == 0
    assert _leaked(mf, train_df, "elements", summary["validation_set_labels"]) == 0
    assert abs(summary["test_fraction_actual"] - FRACTIONS["test_fraction"]) <= TOLERANCE
    val_of_trainval = len(val_df) / (len(train_df) + len(val_df))
    assert abs(val_of_trainval - 0.25) <= TOLERANCE


@pytest.fixture(scope="module")
def small_data():
    """The first 26 rows of the element test data set (few enough to search `index` labels)."""
    with open(TEST_DIR + "test_elements.json") as fp:
        cifs = json.load(fp)
    return pd.read_csv(TEST_DIR + "test_elements.csv", header=0, nrows=26), cifs


# Data set and fractions per split type; the repo data has row2 (O) in every material, so
# `periodictablerows` uses the oxide data, where 0.6/0.25/0.15 is reachable.
SPLIT_CASES = {
    "elements": ("repo_data", FRACTIONS),
    "periodictablerows": (
        "oxide_data",
        {"train_fraction": 0.6, "validation_fraction": 0.25, "test_fraction": 0.15},
    ),
    "periodictablegroups": ("repo_data", FRACTIONS),
    "sgnum": ("repo_data", FRACTIONS),
    "index": ("repo_data", FRACTIONS),
}


@pytest.mark.parametrize("keep_n", [None, [2]])
@pytest.mark.parametrize("method", ["greedy", "search"])
@pytest.mark.parametrize("split_type", list(SPLIT_CASES))
def test_split_properties(request, monkeypatch, tmp_path, split_type, method, keep_n):
    """No leak (apart from `keep_n_elements_in_train`), fractions and label minimum are met.

    `method="search"` disables the greedy fill, so the combination search picks the labels.
    """
    data_name, fractions = SPLIT_CASES[split_type]
    if method == "search":
        monkeypatch.setattr("MatFold.main.GREEDY_FILL_ATTEMPTS", 0)
        if split_type == "index":
            data_name = "small_data"  # 1670 single-material labels exceed the search budget
    df, bulk = request.getfixturevalue(data_name)
    mf = MatFold(df, bulk)
    train_df, val_df, test_df = mf.create_train_validation_test_splits(
        split_type, split_type, **fractions, fraction_tolerance=TOLERANCE,
        keep_n_elements_in_train=keep_n, output_dir=str(tmp_path),
    )
    (summary_path,) = tmp_path.glob("*.summary.json")
    with open(summary_path) as f:
        summary = json.load(f)
    keep = keep_n or []
    trainval_df = pd.concat([train_df, val_df])
    test_labels = summary["test_set_labels"]
    val_labels = summary["validation_set_labels"]

    assert summary["split_method_trainval_test"] == method
    assert summary["split_method_train_val"] == method
    assert _leaked(mf, trainval_df, split_type, test_labels, keep) == 0
    assert _leaked(mf, train_df, split_type, val_labels, keep) == 0
    kept_with_test_label = _leaked(mf, trainval_df, split_type, test_labels) if keep else 0
    assert summary["n_keep_n_elements_in_train_with_test_label"] == kept_with_test_label
    assert abs(len(test_df) / len(mf.df) - fractions["test_fraction"]) <= TOLERANCE
    val_target = fractions["validation_fraction"] / (1 - fractions["test_fraction"])
    assert abs(len(val_df) / len(trainval_df) - val_target) <= TOLERANCE
    assert len(test_labels) >= 1 and len(val_labels) >= 1


@pytest.mark.parametrize("n_test_min", [2, 4])
def test_n_test_min_met(oxide_data, tmp_path, n_test_min):
    """The greedy fill holds out at least `n_test_min` and `n_validation_min` labels."""
    df, bulk = oxide_data
    mf = MatFold(df, bulk)
    *_, summary = _split(
        mf, tmp_path, "elements", n_test_min=n_test_min, n_validation_min=n_test_min
    )
    assert summary["split_method_trainval_test"] == "greedy"
    assert len(summary["test_set_labels"]) >= n_test_min
    assert len(summary["validation_set_labels"]) >= n_test_min


def test_search_when_fill_cannot_reach_n_test_min(oxide_data, tmp_path):
    """Five metals rarely fit under 0.25 unless they are neighbours sharing materials.

    With seed 0 every greedy fill stops short of five test labels; the search finds five.
    """
    df, bulk = oxide_data
    mf = MatFold(df, bulk, seed=0)
    *_, summary = _split(mf, tmp_path, "elements", n_test_min=5)
    assert summary["split_method_trainval_test"] == "search"
    assert len(summary["test_set_labels"]) >= 5
    assert abs(summary["test_fraction_actual"] - FRACTIONS["test_fraction"]) <= TOLERANCE


def test_keep_n_elements_count_in_summary(oxide_data, tmp_path):
    """Binaries kept in train may hold a test element; the summary counts them."""
    df, bulk = oxide_data
    mf = MatFold(df, bulk)
    train_df, val_df, _, summary = _split(mf, tmp_path, "elements", keep_n_elements_in_train=2)
    trainval_df = pd.concat([train_df, val_df])
    n_kept = _leaked(mf, trainval_df, "elements", summary["test_set_labels"])
    assert n_kept > 0
    assert summary["n_keep_n_elements_in_train_with_test_label"] == n_kept
    assert _leaked(mf, trainval_df, "elements", summary["test_set_labels"], [2]) == 0


def test_default_train_label_with_element_split(oxide_data, tmp_path):
    """A `default_train` element next to unchosen elements does not drop materials from the split."""
    df, bulk = oxide_data
    mf = MatFold(df, bulk)
    train_df, val_df, test_df, summary = _split(mf, tmp_path, "elements", default_train=["O"])
    assert len(train_df) + len(val_df) + len(test_df) == len(mf.df)
    assert "O" not in summary["test_set_labels"] + summary["validation_set_labels"]


@pytest.mark.parametrize("parameter", ["default_test", "default_validation"])
def test_kept_materials_with_default_label_raise(repo_mf, tmp_path, parameter):
    """Binaries kept in train that hold a `default_test`/`default_validation` label raise up front.

    9 binaries hold Co; without `keep_n_elements_in_train` the same split runs.
    """
    with pytest.raises(ValueError, match=rf"9 materials kept .* `{parameter}` labels \['Co'\]"):
        repo_mf.create_train_validation_test_splits(
            "elements", "elements", **FRACTIONS, keep_n_elements_in_train=2, **{parameter: ["Co"]},
            output_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []
    repo_mf.create_train_validation_test_splits(
        "elements", "elements", **FRACTIONS, **{parameter: ["Co"]}, output_dir=tmp_path
    )


def test_kept_materials_without_default_label_pass(repo_mf, tmp_path):
    """A `default_test` label that only non-kept materials hold (V: no binary) does not raise."""
    repo_mf.create_train_validation_test_splits(
        "elements", "elements", **FRACTIONS, keep_n_elements_in_train=2, default_test=["V"],
        output_dir=tmp_path,
    )


@pytest.mark.parametrize(
    "defaults, names",
    [
        ({"default_train": ["Co"], "default_test": ["Co"]}, ("default_train", "default_test")),
        ({"default_train": ["Co"], "default_validation": ["Co"]}, ("default_train", "default_validation")),
        ({"default_validation": ["Co"], "default_test": ["Co"]}, ("default_validation", "default_test")),
    ],
)
def test_overlapping_default_labels_raise(repo_mf, tmp_path, defaults, names):
    """A label in two `default_*` lists raises a clear `ValueError` before any file is written."""
    with pytest.raises(ValueError, match=rf"\['Co'\].*`{names[0]}` and `{names[1]}`"):
        repo_mf.create_train_validation_test_splits(
            "elements", "elements", **FRACTIONS, **defaults, output_dir=tmp_path
        )
    assert list(tmp_path.iterdir()) == []


def test_impossible_split_raises_quickly(repo_data, tmp_path):
    """An unreachable target raises the search error (with a hint) within seconds."""
    import time

    df, bulk = repo_data
    mf = MatFold(df, bulk)
    start = time.perf_counter()
    with pytest.raises(ValueError, match="n_test_min"):
        mf.create_train_validation_test_splits(
            "elements", "elements", **FRACTIONS, fraction_tolerance=0.001, n_test_min=10,
            output_dir=str(tmp_path),
        )
    assert time.perf_counter() - start < 5


def test_search_budget_error(repo_data, tmp_path, monkeypatch):
    """With the greedy fill off, `index` labels on 1670 rows exhaust the search budget."""
    monkeypatch.setattr("MatFold.main.GREEDY_FILL_ATTEMPTS", 0)
    df, bulk = repo_data
    mf = MatFold(df, bulk)
    with pytest.raises(ValueError, match="gave up after 100000 checks"):
        _split(mf, tmp_path, "index")


def test_leak_check_raises():
    """`_check_no_label_leak` raises on a train material with a held-out label, unless kept."""
    from MatFold.main import _check_no_label_leak

    train_df = pd.DataFrame(
        {"elements": [["Li", "O"], ["Na"]], "sgnum": ["Fm-3m", "P1"], "nelements": [2, 1]}
    )
    with pytest.raises(ValueError, match="held-out elements"):
        _check_no_label_leak(train_df, "elements", ["O"], [])
    with pytest.raises(ValueError, match="held-out sgnum"):
        _check_no_label_leak(train_df, "sgnum", ["P1"], [2])
    _check_no_label_leak(train_df, "elements", ["O"], [2])
    _check_no_label_leak(train_df, "sgnum", ["P-1"], [])
