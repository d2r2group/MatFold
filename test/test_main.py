"""Tests for the MatFold package's main functionality.

This module contains tests for the core functionality of MatFold, including:
- CIF file conversion
- Split statistics calculation
- Cross-validation split creation
- Leave-one-out split creation
"""

import json
import os

import pandas as pd
import pytest

from MatFold import MatFold, cifs_to_dict

TEST_DIR = "test/"

# Check if output directory exists and delete it
OUTPUT_DIR = TEST_DIR + "output/"
if os.path.exists(OUTPUT_DIR):
    # Remove all files and subdirectories
    for root, dirs, files in os.walk(OUTPUT_DIR, topdown=False):
        for name in files:
            os.remove(os.path.join(root, name))
        for name in dirs:
            os.rmdir(os.path.join(root, name))
    os.rmdir(OUTPUT_DIR)

os.mkdir(OUTPUT_DIR)

def test_cifs_to_dict():
    """Test the cifs_to_dict function by checking if it returns a dictionary with the expected number of entries."""
    bulk_dict = cifs_to_dict(TEST_DIR)
    assert isinstance(bulk_dict, dict)
    assert len(bulk_dict.keys()) == 2


@pytest.fixture
def load_test_data():
    """Load test data from JSON and CSV files and set up test output directory."""
    with open(TEST_DIR + "test.json", "r") as fp:
        cifs = json.load(fp)
    return cifs, pd.read_csv(TEST_DIR + "test.csv", header=None)


def test_statistics(load_test_data):
    """Test the split_statistics method by verifying the statistics sum to 1.0 and have the expected number of crystal systems."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    stats = mfc.split_statistics("crystalsys")
    print(stats)
    assert len(stats.keys()) == 7
    assert pytest.approx(sum(stats.values()), 0.01) == 1.0

def test_split_synonyms(load_test_data):
    """Test the split_statistics method by verifying the statistics sum to 1.0 and have the expected number of crystal systems."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    stats = mfc.split_statistics("crystalsystem")
    stats2 = mfc.split_statistics("spacegroup_number")
    assert len(stats2.keys()) == 41  # of the seed-0 `return_frac=0.5` subsample (v2.0.0 RNG)
    assert len(stats.keys()) == 7
    with pytest.raises(ValueError):
        stats = mfc.split_statistics("non_existent_split")

def test_train_test_splits_index(load_test_data):
    """Test the create_train_test_splits method by creating splits with specific parameters."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    tdf, tdf, _, _, _ = mfc._create_train_test_splits(
        None,
        "index",
        0.7,
        0.3,
        0.05,
        [2],
        [],
        []
    )


def test_train_test_splits_structureid(load_test_data):
    """Test the create_train_test_splits method by creating splits with specific parameters."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    tdf, tdf, _, _, _ = mfc._create_train_test_splits(
        None,
        "structureid",
        0.7,
        0.3,
        0.05,
        [2],
        [],
        [],
    )


def test_train_test_splits_chemsys(load_test_data):
    """Test the create_train_test_splits method by creating splits with specific parameters."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    stats = mfc.split_statistics("chemsys")
    print(stats, flush=True)
    tdf, tdf, _, _, _ = mfc._create_train_test_splits(
        None,
        "chemsys",
        0.7,
        0.3,
        fraction_tolerance=0.05,
        keep_n_elements_in_train=[],
        default_train=["Mg-O-Ti", "Ce-Fe-O"],
        default_test=["O-Ti-Y", "Fe-O-Ti"],
    )


def test_train_test_splits_crystalsys(load_test_data):
    """Test the create_train_test_splits method by creating splits with specific parameters."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=1.0, always_include_n_elements=None)
    stats = mfc.split_statistics("crystalsys")
    print(stats, flush=True)
    tdf, tdf, _, _, _ = mfc._create_train_test_splits(
        None,
        "crystalsys",
        0.7,
        0.3,
        fraction_tolerance=0.05,
        keep_n_elements_in_train=[],
        default_train=[],
        default_test=["tetragonal"],
    )

def test_train_validation_test_splits(load_test_data):
    """Test the create_train_validation_test_splits method by creating splits with specific parameters."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=1.0, always_include_n_elements=None)
    tdf, vdf, tdf = mfc.create_train_validation_test_splits(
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
        output_dir=OUTPUT_DIR,
    )

def test_train_validation_test_splits_noval(load_test_data):
    """Test the create_train_validation_test_splits method by creating splits with specific parameters."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=1.0, always_include_n_elements=None)
    tdf, vdf, tdf = mfc.create_train_validation_test_splits(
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
        output_dir=OUTPUT_DIR,
    )


def test_create_nested_splits(load_test_data):
    """Test the create_nested_splits method by creating splits with specific parameters."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    mfc.create_nested_splits(
        "crystalsys",
        n_outer_splits=0,
        n_inner_splits=0,
        fraction_upper_limit=0.8,
        keep_n_elements_in_train=2,
        min_train_test_factor=None,
        output_dir=OUTPUT_DIR,
        verbose=True,
    )


def test_create_loo_split(load_test_data):
    """Test the create_loo_split method by creating a leave-one-out split for the 'Fe' element."""
    cifs, data = load_test_data
    mfc = MatFold(data, cifs, return_frac=0.5, always_include_n_elements=None)
    mfc.create_loo_split(
        "elements",
        "Fe",
        keep_n_elements_in_train=None,
        output_dir=OUTPUT_DIR,
        verbose=True,
    )


# --- Reproducibility (plan step 1) ---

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


def _raising_split(mf, out_dir):
    """Make a split that raises after the label search has started (unreachable `n_test_min`)."""
    with pytest.raises(ValueError):
        mf.create_train_validation_test_splits(
            "index", "crystalsys", 0.6, 0.2, 0.2,
            n_test_min=1000, write_base_str="raises", output_dir=str(out_dir),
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
            MatFold.from_json(data, cifs, str(first / json_name), output_dir=str(second))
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
            data, cifs, str(json_path), create_splits=False, enforce_checksums=enforce_checksums
        )
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def test_json_records_library_versions(load_test_data, tmp_path):
    """The JSON records the installed MatFold, pymatgen and spglib versions."""
    from importlib.metadata import version

    from MatFold import __version__

    _, serialized = _write_json(load_test_data, tmp_path)
    assert serialized["MatFold"] == f"v{__version__}"
    assert serialized["pymatgen"] == version("pymatgen")
    assert serialized["spglib"] == version("spglib")


def test_from_json_no_warning_for_current_json(load_test_data, tmp_path):
    """A JSON written by the installed versions loads without MatFold warnings."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert not [m for m in messages if "MatFold" in m]


@pytest.mark.parametrize("library", ["pymatgen", "spglib"])
def test_from_json_warns_on_library_version_mismatch(load_test_data, tmp_path, library):
    """`from_json` warns when the JSON's pymatgen or spglib version differs from the installed one."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    serialized[library] = "0.0.1"
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert any(library in m and "0.0.1" in m for m in messages)


def test_from_json_warns_on_pre_v2_json(load_test_data, tmp_path):
    """`from_json` warns on a JSON written before v2.0.0 (no library versions recorded)."""
    json_path, serialized = _write_json(load_test_data, tmp_path)
    serialized["MatFold"] = "v1.3.3"
    del serialized["pymatgen"], serialized["spglib"]
    messages = _from_json_warnings(load_test_data, json_path, serialized)
    assert any("v1.3.3" in m and "2.0.0" in m for m in messages)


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


# --- End-to-end regression (plan step 6b) ---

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
    """Return the index of each row of `train_df` holding a held-out label, apart from `keep_n` materials (D3)."""
    keep_n = [keep_n] if isinstance(keep_n, int) else keep_n or []
    rows = mf.df.loc[train_df.index]
    return [
        index
        for index, row in rows.iterrows()
        if set(row[split_type]) & set(held_out_df_labels) and row["nelements"] not in keep_n
    ]


def _e2e_tvt(mf, out_dir, split_type_validation, split_type_test, kwargs):
    """Make one train/validation/test split and return its leak problems (D3 exception applied)."""
    fractions = {"train_fraction": 0.6, "validation_fraction": 0.2, "test_fraction": 0.2}
    fractions.update(kwargs)
    train_df, val_df, _ = mf.create_train_validation_test_splits(
        split_type_validation, split_type_test, **fractions, output_dir=str(out_dir)
    )
    (summary_path,) = [
        p for p in out_dir.glob("*.summary.json")
        if p.name.startswith(f"mf.{split_type_validation}-val_{split_type_test}-test_")
    ]
    with open(summary_path) as f:
        summary = json.load(f)
    keep_n = kwargs.get("keep_n_elements_in_train")
    problems = []
    if split_type_test in ELEMENT_SPLIT_TYPES:
        leaked = _e2e_leaks(
            mf, split_type_test, keep_n, pd.concat([train_df, val_df]), summary["test_set_labels"]
        )
        if leaked:
            problems.append(f"{out_dir.name}/{summary_path.name}: {len(leaked)} train/val rows hold a test label")
    if split_type_validation in ELEMENT_SPLIT_TYPES:
        leaked = _e2e_leaks(
            mf, split_type_validation, keep_n, train_df, summary["validation_set_labels"]
        )
        if leaked:
            problems.append(f"{out_dir.name}/{summary_path.name}: {len(leaked)} train rows hold a validation label")
    return problems


def _e2e_from_json_problems(data, cifs, first, second):
    """Rerun every split JSON in `first` with `from_json` into `second`; return the CSV mismatches."""
    for json_name in _split_files(first, ".json"):
        if not json_name.endswith(".summary.json"):
            MatFold.from_json(data, cifs, str(first / json_name), output_dir=str(second))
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
    first, second, raised = tmp_path / "first", tmp_path / "second", tmp_path / "raised"
    for d in (first, second, raised):
        d.mkdir()
    problems = []

    mf = MatFold(data, cifs)
    for i, (split_type_validation, split_type_test, kwargs) in enumerate(E2E_TVT_SPLITS):
        if i == 2:
            _raising_split(mf, raised)  # its JSON is written before it raises; keep it apart
        problems += _e2e_tvt(mf, first, split_type_validation, split_type_test, kwargs)
    mf.create_nested_splits(
        "crystalsys", n_outer_splits=3, n_inner_splits=2, keep_n_elements_in_train=2,
        output_dir=str(first),
    )
    loo_train_df, _ = mf.create_loo_split(
        "elements", "Fe", keep_n_elements_in_train=2, output_dir=str(first)
    )
    if _e2e_leaks(mf, "elements", 2, loo_train_df, ["Fe"]):
        problems.append("LOO Fe: train rows hold Fe")
    problems += _e2e_from_json_problems(data, cifs, first, second)

    with open(TEST_DIR + "test_elements.json") as fp:
        small_cifs = json.load(fp)
    small_data = pd.read_csv(TEST_DIR + "test_elements.csv", header=0)
    small_first, small_second = tmp_path / "small_first", tmp_path / "small_second"
    small_first.mkdir()
    small_second.mkdir()
    problems += _e2e_tvt(MatFold(small_data, small_cifs), small_first, "elements", "elements", {})
    problems += _e2e_from_json_problems(small_data, small_cifs, small_first, small_second)

    # 5 splits x 3 CSVs; 3 outer x (1 + 2 inner) x train/test + summary; LOO train/test + summary
    assert len(_split_files(first, ".csv")) == 5 * 3 + (3 * 3 * 2 + 1) + (2 + 1)
    assert not problems, "\n".join(problems)
