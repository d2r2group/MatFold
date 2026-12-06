"""Tests for object passthrough.

pymatgen `Structure`s, ASE `Atoms` and numpy arrays in `df` columns and as `bulk_dict` values:
the data checksum, the value forms `bulk_dict` accepts, and the objects in the returned
DataFrames. The ASE cases are skipped when `ase` is not installed.
"""

import json
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Structure

from MatFold import MatFold

TEST_DIR = Path(__file__).parent
SPLIT_JSON = "mf.index-val_chemsys-test_0.6-0.2-0.2.json"
SPLIT_KWARGS = {
    "split_type_validation": "index",
    "split_type_test": "chemsys",
    "train_fraction": 0.6,
    "validation_fraction": 0.2,
    "test_fraction": 0.2,
}


@pytest.fixture(scope="module")
def test_data():
    """`bulk_dict` (as `as_dict()` dictionaries) and `df` of `test/test.json` and `test/test.csv`."""
    with open(TEST_DIR / "test.json") as fp:
        cifs = json.load(fp)
    return cifs, pd.read_csv(TEST_DIR / "test.csv", header=None)


def _structure_ids(df):
    return [str(tag).split(":")[0] for tag in df.iloc[:, 0]]


@pytest.fixture(scope="module")
def small_test_data(test_data):
    """`test_data` with one row per bulk ID (250 rows), for the slow object-cell checksums."""
    cifs, data = test_data
    first_rows = ~pd.Series(_structure_ids(data)).duplicated().to_numpy()
    return cifs, data[first_rows].reset_index(drop=True)


def _to_atoms(structure):
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_atoms(structure)


def _with_structure_column(cifs, data):
    """Copy of `data` with a `structure` column of pymatgen `Structure`s (one object per bulk ID)."""
    structures = {sid: Structure.from_dict(d) for sid, d in cifs.items()}
    df = data.copy()
    df["structure"] = pd.Series(
        [structures[s] for s in _structure_ids(df)], index=df.index, dtype=object
    )
    return df


def _checksum(df, cifs):
    return MatFold(df, cifs).serialized["data_checksums"][0]


def _files(out_dir, suffix=".csv"):
    return {
        name: (out_dir / name).read_bytes()
        for name in sorted(os.listdir(out_dir))
        if name.endswith(suffix)
    }


def _assert_holds_original_objects(returned_df, df, columns):
    for column in columns:
        for idx in returned_df.index:
            assert returned_df.at[idx, column] is df.at[idx, column]


# --- Returned DataFrames hold the original objects ---


def test_split_dataframes_hold_original_objects(small_test_data, tmp_path):
    """`create_train_validation_test_splits` and `create_loo_split` return the objects of `df`."""
    pytest.importorskip("ase")
    cifs, data = small_test_data
    df = _with_structure_column(cifs, data)
    df["atoms"] = pd.Series(
        [_to_atoms(s) for s in df["structure"]], index=df.index, dtype=object
    )
    mf = MatFold(df, cifs)

    returned = mf.create_train_validation_test_splits(
        **SPLIT_KWARGS, output_dir=str(tmp_path)
    )
    assert sum(len(x) for x in returned) == len(df)
    for returned_df in returned:
        _assert_holds_original_objects(returned_df, df, ["structure", "atoms"])

    loo = mf.create_loo_split("elements", "Fe", output_dir=str(tmp_path))
    assert isinstance(loo, tuple) and len(loo) == 2
    assert sum(len(x) for x in loo) == len(df)
    for returned_df in loo:
        assert list(returned_df.columns) == list(df.columns)
        _assert_holds_original_objects(returned_df, df, ["structure", "atoms"])
    # The CSV files hold the string form.
    train_csv = pd.read_csv(tmp_path / "mf.elements.loo.Fe.train.csv")
    assert train_csv["structure"].iloc[0] == str(loo[0]["structure"].iloc[0])


# --- Data checksum of object cells ---


def test_structure_checksum_stable_and_exact(small_test_data):
    """Equal across constructions and an `as_dict()` round trip; changes when one position moves."""
    cifs, data = small_test_data
    df = _with_structure_column(cifs, data)
    checksum = _checksum(df, cifs)
    assert _checksum(df, cifs) == checksum

    round_trip = df.copy()
    round_trip["structure"] = [
        Structure.from_dict(s.as_dict()) for s in df["structure"]
    ]
    assert _checksum(round_trip, cifs) == checksum

    moved = df.copy()
    shifted = moved.at[0, "structure"].copy()
    shifted.translate_sites([0], [1e-6, 0, 0], frac_coords=True, to_unit_cell=False)
    moved.at[0, "structure"] = shifted
    assert _checksum(moved, cifs) != checksum


def test_atoms_checksum_stable_and_exact(small_test_data):
    """ASE `Atoms`: equal for copies; changes when one position moves (same cell and formula)."""
    pytest.importorskip("ase")
    cifs, data = small_test_data
    df = _with_structure_column(cifs, data)
    df["structure"] = [_to_atoms(s) for s in df["structure"]]
    checksum = _checksum(df, cifs)

    copied = df.copy()
    copied["structure"] = [a.copy() for a in df["structure"]]
    assert _checksum(copied, cifs) == checksum

    moved = df.copy()
    shifted = moved.at[0, "structure"].copy()
    shifted.positions[0, 0] += 1e-6
    moved.at[0, "structure"] = shifted
    assert _checksum(moved, cifs) != checksum


def test_numpy_array_checksum(small_test_data):
    """Numpy array cells are hashed by dtype, shape and data."""
    cifs, data = small_test_data
    df = data.copy()
    df["array"] = pd.Series(
        [np.arange(3.0) + i for i in range(len(df))], index=df.index, dtype=object
    )
    checksum = _checksum(df, cifs)
    df.at[0, "array"] = np.arange(3.0) + 1e-12
    assert _checksum(df, cifs) != checksum
    df.at[0, "array"] = np.arange(3, dtype=np.int64)
    assert _checksum(df, cifs) != checksum


def test_plain_columns_checksum_unchanged(test_data):
    """A df without object cells keeps the `pd.util.hash_pandas_object` checksum."""
    import hashlib

    cifs, data = test_data
    expected = int(
        hashlib.md5(
            np.array(pd.util.hash_pandas_object(data, index=True).values).tobytes()
        ).hexdigest(),
        16,
    )
    assert _checksum(data, cifs) == expected


@pytest.mark.parametrize(
    "bad_cell", [[1, 2], {"a": 1}, np.array([object()], dtype=object)]
)
def test_unsupported_unhashable_cell_raises(test_data, bad_cell):
    """An unhashable cell of an unsupported type raises a `ValueError` naming the column."""
    cifs, data = test_data
    df = data.copy()
    df["extra"] = pd.Series([None] * len(df), index=df.index, dtype=object)
    df.at[0, "extra"] = bad_cell
    with pytest.raises(ValueError, match="`extra`.*write_data_checksums=False"):
        MatFold(df, cifs)
    MatFold(df, cifs, write_data_checksums=False)


def test_checksum_equal_in_init_and_from_json(small_test_data, tmp_path):
    """`from_json` with `enforce_checksums=True` accepts the df of objects it was written with."""
    pytest.importorskip("ase")
    cifs, data = small_test_data
    df = _with_structure_column(cifs, data)
    df["atoms"] = pd.Series(
        [_to_atoms(s) for s in df["structure"]], index=df.index, dtype=object
    )
    MatFold(df, cifs).create_train_validation_test_splits(
        **SPLIT_KWARGS, output_dir=str(tmp_path)
    )
    MatFold.from_json(df, cifs, str(tmp_path / SPLIT_JSON), create_splits=False)

    moved = df.copy()
    shifted = moved.at[0, "structure"].copy()
    shifted.translate_sites([0], [1e-6, 0, 0], frac_coords=True, to_unit_cell=False)
    moved.at[0, "structure"] = shifted
    with pytest.raises(ValueError, match="Data in `df`"):
        MatFold.from_json(moved, cifs, str(tmp_path / SPLIT_JSON), create_splits=False)


# --- `bulk_dict` value forms ---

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


def _bulk_dict_forms(cifs):
    pytest.importorskip("ase")
    structures = {sid: Structure.from_dict(d) for sid, d in cifs.items()}
    return {
        "dict": cifs,
        "structure": structures,
        "atoms": {sid: _to_atoms(s) for sid, s in structures.items()},
    }


def test_bulk_dict_forms_give_identical_splits(test_data, tmp_path):
    """Dicts, `Structure`s and `Atoms` give the same split labels and the same split files."""
    cifs, data = test_data
    forms = _bulk_dict_forms(cifs)
    labels, files = {}, {}
    for name, bulk_dict in forms.items():
        out_dir = tmp_path / name
        out_dir.mkdir()
        mf = MatFold(data, bulk_dict)
        labels[name] = mf.df[LABEL_COLUMNS]
        mf.create_train_validation_test_splits(**SPLIT_KWARGS, output_dir=str(out_dir))
        mf.create_loo_split("elements", "Fe", output_dir=str(out_dir))
        files[name] = _files(out_dir)
    for name in ("structure", "atoms"):
        pd.testing.assert_frame_equal(labels[name], labels["dict"])
        assert files[name] == files["dict"]


@pytest.mark.parametrize("written_with", ["dict", "structure", "atoms"])
def test_from_json_accepts_other_bulk_dict_form(test_data, tmp_path, written_with):
    """A JSON written with one `bulk_dict` form is reproduced from each other form."""
    cifs, data = test_data
    forms = _bulk_dict_forms(cifs)
    written_dir = tmp_path / "written"
    written_dir.mkdir()
    MatFold(data, forms[written_with]).create_train_validation_test_splits(
        **SPLIT_KWARGS,
        output_dir=str(written_dir),
    )
    expected = _files(written_dir)
    for name, bulk_dict in forms.items():
        if name == written_with:
            continue
        out_dir = tmp_path / name
        out_dir.mkdir()
        MatFold.from_json(
            data, bulk_dict, str(written_dir / SPLIT_JSON), output_dir=str(out_dir)
        )
        assert _files(out_dir) == expected


def test_bulk_dict_unsupported_value_raises(test_data):
    """A `bulk_dict` value of an unsupported type raises a `TypeError`."""
    cifs, data = test_data
    bulk_dict = dict(cifs)
    bulk_dict[next(iter(bulk_dict))] = "not a structure"
    with pytest.raises(TypeError, match="expected a pymatgen `Structure`"):
        MatFold(data, bulk_dict)


def test_import_does_not_import_ase():
    """`import MatFold` does not import `ase` (checked in a fresh interpreter)."""
    result = subprocess.run(
        [sys.executable, "-c", "import sys, MatFold; assert 'ase' not in sys.modules"],
        env={**os.environ, "PYTHONPATH": str(TEST_DIR.parent / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_nested_as_dict_objects_checksum(small_test_data):
    """A `Structure` with `Magmom` site properties (objects nested in `as_dict()`) is checksummed."""
    from pymatgen.core import Lattice
    from pymatgen.electronic_structure.core import Magmom

    from MatFold.main import _df_checksum

    def with_magmoms(z):
        structure = Structure(
            Lattice.cubic(3.0), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]]
        )
        structure.add_site_property("magmom", [Magmom([0, 0, z]), Magmom([0, 0, -z])])
        return pd.DataFrame({"structure": pd.Series([structure], dtype=object)})

    assert _df_checksum(with_magmoms(1.0)) == _df_checksum(with_magmoms(1.0))
    assert _df_checksum(with_magmoms(1.0)) != _df_checksum(with_magmoms(2.0))


class _FakeAtoms:
    """An ASE-like `Atoms` (duck typed) with a given cell."""

    def __init__(self, cell):
        self._cell = np.asarray(cell, dtype=float)

    def get_cell(self):
        return self._cell

    def get_chemical_symbols(self):
        return ["H", "H"]

    def get_scaled_positions(self, wrap=True):
        return np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])

    def get_pbc(self):
        return np.array([False, False, False])


def test_atoms_without_3d_cell_raises():
    """An ASE-like `Atoms` with a zero cell (a molecule) raises a clear `ValueError`."""
    from MatFold.main import _to_structure

    with pytest.raises(ValueError, match="without a 3D cell"):
        _to_structure(_FakeAtoms(np.zeros((3, 3))), "molecule")
    assert _to_structure(
        _FakeAtoms(np.eye(3) * 3.0), "box"
    ).lattice.volume == pytest.approx(27.0)


def test_bulk_dict_checksum_separates_keys():
    """Key sets that concatenate to the same string differ; non-string keys raise."""
    from MatFold.main import _bulk_dict_checksum

    assert _bulk_dict_checksum({"ab": 0, "c": 0}) != _bulk_dict_checksum(
        {"a": 0, "bc": 0}
    )
    assert _bulk_dict_checksum({"a": 0, "b": 1}) == _bulk_dict_checksum(
        {"b": 2, "a": 3}
    )
    with pytest.raises(ValueError, match="keys must be strings.*`int`"):
        _bulk_dict_checksum({"a": 0, 1: 0})
