"""Input structures, data checksums, split JSON versions and split output files.

Public names:

- `SYMPREC` may be set, as `MatFold.data.SYMPREC = ...`; `MatFold.__init__` reads it and records
  it in the split JSON.
- `cifs_to_dict` (also importable as `from MatFold import cifs_to_dict`).
"""

from __future__ import annotations
import hashlib
import json
import os
import re
import warnings
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.core import IStructure, Lattice, Structure

from ._version import __version__


# Symmetry tolerance (in Å) of pymatgen's `SpacegroupAnalyzer`, which determines the `sgnum`,
# `pointgroup` and `crystalsys` labels. May be set (`MatFold.data.SYMPREC = ...`) before
# constructing a `MatFold`; the split JSON records the value used.
SYMPREC = 0.1

# Methods by which an ASE `Atoms`-like object is recognized (duck typing; `ase` is never imported).
_ASE_LIKE_METHODS = (
    "get_cell",
    "get_chemical_symbols",
    "get_scaled_positions",
    "get_pbc",
)

# Keys of `as_dict()` output that name the class or library version, not the data.
_AS_DICT_META_KEYS = ("@module", "@class", "@version")

# JSONs written by earlier versions (global RNG, naive branch) may not reproduce their splits.
_FIRST_REPRODUCIBLE_VERSION = (2, 0, 0)

# Libraries whose versions affect the splits, recorded under one JSON key, with what they affect:
# pymatgen (a wrapper around pymatgen-core, which holds the code) and spglib the symmetry labels,
# numpy the random draws (NEP 19 does not promise a stable `Generator` stream across versions).
_LIBRARY_VERSIONS_KEY = "library_versions"
_RECORDED_LIBRARIES = ("pymatgen", "pymatgen-core", "spglib", "numpy")
_RECORDED_LIBRARY_EFFECTS = {
    "pymatgen": "Symmetry labels",
    "pymatgen-core": "Symmetry labels",
    "spglib": "Symmetry labels",
    "numpy": "Random draws",
}


def _is_ase_like(obj: Any) -> bool:
    """Return whether `obj` looks like an ASE `Atoms` object."""
    return all(callable(getattr(obj, m, None)) for m in _ASE_LIKE_METHODS)


def _is_pymatgen_like(obj: Any) -> bool:
    """Return whether `obj` has a callable `as_dict` (pymatgen `MSONable`-like)."""
    return callable(getattr(obj, "as_dict", None))


def _to_structure(value: Any, structure_id: str) -> Structure:
    """Return a pymatgen `Structure` from a `bulk_dict` value.

    Accepts a `Structure` or `IStructure` (returned as is), an ASE-like `Atoms` (built from its
    cell, symbols, scaled positions and pbc, without importing `ase`; its cell must have a
    nonzero volume) or a `Structure.as_dict()` dictionary.
    """
    if isinstance(value, IStructure):
        return value
    if _is_ase_like(value):
        cell = np.asarray(value.get_cell(), dtype=np.float64)
        if abs(np.linalg.det(cell)) < 1e-8:
            raise ValueError(
                f"Error: `bulk_dict` value of {structure_id} is an ASE `Atoms` without a 3D cell "
                "(zero cell volume, e.g. a molecule); bulk structures need a periodic cell.",
            )
        lattice = Lattice(cell, pbc=tuple(bool(x) for x in value.get_pbc()))
        return Structure(
            lattice,
            value.get_chemical_symbols(),
            value.get_scaled_positions(wrap=False),
        )
    if isinstance(value, dict):
        return Structure.from_dict(value)
    raise TypeError(
        f"Error: `bulk_dict` value of {structure_id} has type `{type(value).__name__}`; expected a "
        "pymatgen `Structure`, an ASE `Atoms` or a `Structure.as_dict()` dictionary.",
    )


def cifs_to_dict(directory: str | os.PathLike) -> dict[str, dict[str, Any]]:
    """Convert a directory of cif files into a dictionary.

    With keys '<filename>' (of `<filename>.cif`) and values 'pymatgen dictionary'
    (parsed from `<filename>.cif`). The extension is matched case-insensitively, and only
    the final one is removed (`a.cif.cif` -> `a.cif`).

    :param directory: Directory where cif files are stored
    :return: Dictionary of cif files with keys '<filename>' (of `<filename>.cif`), in file
    name order. Can be used as input `bulk_dict` to `MatFold` class
    :raises ValueError: If two files differ only in the case of their extension
    (e.g. `a.cif` and `a.CIF`).
    """
    output_dict = {}
    for x in sorted(os.listdir(directory)):
        name, extension = os.path.splitext(x)
        if extension.lower() != ".cif":
            continue
        if name in output_dict:
            raise ValueError(
                f"Error: {directory} holds several cif files named `{name}` "
                "(differing only in the case of their extension)."
            )
        output_dict[name] = Structure.from_file(os.path.join(directory, x)).as_dict()
    return output_dict


def _strip_as_dict_meta(obj: Any) -> Any:
    """Return `obj` with the `@module`, `@class` and `@version` keys removed at every level."""
    if isinstance(obj, dict):
        return {
            k: _strip_as_dict_meta(v)
            for k, v in obj.items()
            if k not in _AS_DICT_META_KEYS
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_as_dict_meta(v) for v in obj]
    return obj


def _json_default(obj: Any) -> Any:
    """Turn numpy values (e.g. in pymatgen `properties`) into JSON-serializable ones."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _as_dict_json_default(obj: Any) -> Any:
    """Like `_json_default`, and turn nested pymatgen-like objects into their stripped `as_dict()`.

    Nested objects (e.g. `Magmom` site properties) lose the `@module`, `@class` and `@version`
    keys, like the top-level `as_dict()`.
    """
    if _is_pymatgen_like(obj):
        return _strip_as_dict_meta(obj.as_dict())
    return _json_default(obj)


def _array_bytes(arr: np.ndarray) -> bytes:
    """Return dtype, shape and data of a numeric numpy array as bytes."""
    if arr.dtype.hasobject:
        raise TypeError("numpy arrays of dtype object are not supported")
    arr = np.ascontiguousarray(arr)
    return f"{arr.dtype.str}{arr.shape}".encode() + arr.tobytes()


def _object_cell_bytes(cell: Any) -> bytes | None:
    """Return a canonical byte form of a structure-like or array cell, or `None` for other cells.

    numpy arrays: dtype, shape and data. ASE-like `Atoms`: symbols, cell, scaled positions and
    pbc as fixed-dtype arrays. pymatgen-like objects: `as_dict()` as sorted-key JSON without the
    `@module`, `@class` and `@version` keys, at every level (also in objects nested in it, such as
    `Magmom` site properties). Floats are taken bit for bit (no tolerance).
    """
    if isinstance(cell, np.ndarray):
        return b"ndarray:" + _array_bytes(cell)
    if _is_ase_like(cell):
        parts = [
            np.array(cell.get_chemical_symbols(), dtype=str),
            np.asarray(cell.get_cell(), dtype=np.float64),
            np.asarray(cell.get_scaled_positions(wrap=False), dtype=np.float64),
            np.asarray(cell.get_pbc(), dtype=np.bool_),
        ]
        return b"atoms:" + b"|".join(_array_bytes(x) for x in parts)
    if _is_pymatgen_like(cell):
        as_dict = _strip_as_dict_meta(cell.as_dict())
        return (
            b"as_dict:"
            + json.dumps(
                as_dict, sort_keys=True, default=_as_dict_json_default
            ).encode()
        )
    return None


def _df_checksum(df: pd.DataFrame) -> int:
    """Return the checksum of `df` (values and index) written to and checked from the JSON.

    Columns holding only hashable values are hashed with `pd.util.hash_pandas_object`. In
    object columns, pymatgen-like objects (`as_dict()`), ASE-like `Atoms` and numpy arrays are
    first replaced by an md5 digest of a canonical byte form (see `_object_cell_bytes`), so the
    checksum is equal for equal data across sessions and changes when, e.g., one atomic
    position moves. It is exact: float values that differ in the last bit change it. Any other
    unhashable cell raises a `ValueError`.
    """
    replaced: dict[Any, list] = {}
    for column in df.columns:
        values = df[column]
        if values.dtype != object:
            continue
        new_values, changed = [], False
        for cell in values:
            try:
                cell_bytes = _object_cell_bytes(cell)
            except TypeError as err:
                raise ValueError(
                    f"Error: Cannot compute the data checksum of column `{column}`: {err}. "
                    "Set `write_data_checksums=False` (or `enforce_checksums=False` in `from_json`) "
                    "to skip the checksum.",
                ) from err
            if cell_bytes is None:
                try:
                    hash(cell)
                except TypeError as err:
                    raise ValueError(
                        f"Error: Column `{column}` holds an unhashable value of type "
                        f"`{type(cell).__name__}`, which the data checksum does not support "
                        "(supported: hashable values, pymatgen-like objects with `as_dict()`, "
                        "ASE-like `Atoms` and numeric numpy arrays). Set `write_data_checksums=False` "
                        "(or `enforce_checksums=False` in `from_json`) to skip the checksum.",
                    ) from err
                new_values.append(cell)
            else:
                new_values.append(
                    f"<{type(cell).__name__} md5:{hashlib.md5(cell_bytes).hexdigest()}>"
                )
                changed = True
        if changed:
            replaced[column] = new_values
    if replaced:
        df = df.copy()
        for column, new_values in replaced.items():
            df[column] = pd.Series(new_values, index=df.index, dtype=object)
    row_hashes = np.array(pd.util.hash_pandas_object(df, index=True).values)
    return int(hashlib.md5(row_hashes.tobytes()).hexdigest(), 16)


def _bulk_dict_checksum(bulk_dict: dict[str, Any]) -> int:
    """Return the checksum of the keys of `bulk_dict` (not its values, so any value form matches).

    Each key is followed by a NUL separator, so `{"ab", "c"}` and `{"a", "bc"}` differ. (MatFold
    before v2.0.0 had no separator, so its stored checksums differ from these.)

    :raises ValueError: If a key is not a string.
    """
    non_str = [key for key in bulk_dict if not isinstance(key, str)]
    if non_str:
        raise ValueError(
            f"Error: `bulk_dict` keys must be strings (structure IDs); found {len(non_str)} other keys, "
            f"e.g. {non_str[0]!r} of type `{type(non_str[0]).__name__}`.",
        )
    bdh = hashlib.md5()
    for b in sorted(bulk_dict):
        bdh.update(b.encode("utf-8"))
        bdh.update(b"\0")
    return int(bdh.hexdigest(), 16)


def _installed_version(package: str) -> str | None:
    """Return the installed version of `package`, or `None` if it is not installed."""
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _version_tuple(version_str: str) -> tuple[int, ...]:
    """Return the leading numeric release of a version string, e.g. `v1.3.4.dev1+g8a1` -> `(1, 3, 4)`."""
    match = re.match(r"v?(\d+(?:\.\d+)*)", version_str)
    return tuple(int(x) for x in match.group(1).split(".")) if match else ()


def _json_param_default(obj: Any) -> Any:
    """Turn paths and numpy values in split parameters into JSON-serializable ones."""
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    return _json_default(obj)


def _written_before_v2(serialized_dict: dict) -> bool:
    """Return whether a loaded MatFold JSON was written before v2.0.0.

    Every JSON since v2.0.0 records library versions under `library_versions`; checking for
    that key as well keeps development builds before the v2.0.0 tag (which report e.g.
    v1.3.4.dev1) from counting, unless they predate the key.
    """
    json_version = str(serialized_dict.get("MatFold", "unknown"))
    return (
        _version_tuple(json_version) < _FIRST_REPRODUCIBLE_VERSION
        and _LIBRARY_VERSIONS_KEY not in serialized_dict
    )


def _warn_on_json_versions(serialized_dict: dict, json_file: str | os.PathLike) -> None:
    """Warn if the JSON cannot reproduce its splits exactly with the installed versions.

    :param serialized_dict: Loaded MatFold JSON.
    :param json_file: Path of the JSON, for the warning messages.
    """
    json_version = str(serialized_dict.get("MatFold", "unknown"))
    if _written_before_v2(serialized_dict):
        warnings.warn(
            f"MatFold JSON {json_file} was written by MatFold {json_version}, before v2.0.0. "
            f"Its splits may differ under MatFold v{__version__} (random draws and label "
            "selection changed); install the version that wrote it to regenerate them.",
            UserWarning,
            stacklevel=3,
        )
    recorded = serialized_dict.get(_LIBRARY_VERSIONS_KEY, {})
    for library in _RECORDED_LIBRARIES:
        if library not in recorded:
            continue
        installed = _installed_version(library)
        if recorded[library] != installed:
            warnings.warn(
                f"MatFold JSON {json_file} was written with {library} {recorded[library]}, "
                f"but {library} {installed} is installed. {_RECORDED_LIBRARY_EFFECTS[library]} "
                "(and so the splits) may differ.",
                UserWarning,
                stacklevel=3,
            )


def _warn_on_json_constants(
    serialized_dict: dict, json_file: str | os.PathLike, greedy_fill_attempts: int
) -> None:
    """Warn if the JSON recorded a split-changing constant that differs from its current value.

    `symprec` (from `SYMPREC`) changes the symmetry labels. `greedy_fill_attempts` (the current
    `MatFold.labels.GREEDY_FILL_ATTEMPTS`, passed in) changes which labels a
    train/validation/test split holds out; nested and leave-one-out splits use no greedy fill,
    so it is not checked for them. A JSON without these fields gives no warning.

    :param serialized_dict: Loaded MatFold JSON.
    :param json_file: Path of the JSON, for the warning messages.
    :param greedy_fill_attempts: Current value of `MatFold.labels.GREEDY_FILL_ATTEMPTS`.
    """
    current = {"symprec": SYMPREC}
    if (
        serialized_dict.get("split_function_called")
        == "create_train_validation_test_splits"
    ):
        current["greedy_fill_attempts"] = greedy_fill_attempts
    effects = {
        "symprec": "`MatFold.data.SYMPREC` is {}. Symmetry labels",
        "greedy_fill_attempts": "`MatFold.labels.GREEDY_FILL_ATTEMPTS` is {}. Held-out labels",
    }
    for name, value in current.items():
        if name in serialized_dict and serialized_dict[name] != value:
            warnings.warn(
                f"MatFold JSON {json_file} was written with {name} {serialized_dict[name]}, but "
                f"{effects[name].format(value)} (and so the splits) may differ.",
                UserWarning,
                stacklevel=3,
            )


def _split_path(output_dir: str | os.PathLike, write_base_str: str, *parts: Any) -> str:
    """Return the path `<output_dir>/<write_base_str>.<part>.<part>...` of a split output file."""
    return os.path.join(output_dir, ".".join([write_base_str, *map(str, parts)]))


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
