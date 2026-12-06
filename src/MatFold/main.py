"""MatFold: A package for systematic insights into materials discovery models' performance.

This module provides functionality for creating standardized chemical cross-validation protocols
and analyzing model performance across different materials categories.
"""

from __future__ import annotations
import copy
import json
import os
import warnings
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from . import data, labels
from ._version import __version__
from .data import (
    _LIBRARY_VERSIONS_KEY,
    _RECORDED_LIBRARIES,
    _bulk_dict_checksum,
    _create_and_save_split_dfs,
    _df_checksum,
    _installed_version,
    _json_param_default,
    _split_path,
    _to_structure,
    _warn_on_json_constants,
    _warn_on_json_versions,
    _written_before_v2,
)
from .labels import (
    MULTI_LABEL_SPLIT_TYPES,
    SPLIT_LABEL_COLUMNS,
    _canonical_split_type,
    _get_split_set_indices,
    _get_train_test_indices,
    _get_unique_split_possibilities,
    _has_any_label,
    _kept_indices,
    _LabelCoverage,
    _select_test_labels,
)
from .utils import (
    _KFold,
    _as_list,
    _check_default_labels_disjoint,
    _check_kept_hold_no_default_label,
    _check_no_label_leak,
    _check_split_dfs,
    _check_split_indices_passed,
    _validate_inputs,
    _validate_train_validation_test_fractions,
    _warn_on_absent_labels,
)


class MatFold:
    """A class for handling materials data and creating cross-validation splits.

    This class provides functionality for processing materials data and creating
    various types of cross-validation splits based on the following criteria
    (strings may also contain underscores at any point, e.g. `chemical_system`):
    - `index` (or `random`)
    - `structureid` (or `structure`)
    - `composition` (or `comp`)
    - `chemsys` (or `chemicalsystem`)
    - `sgnum` (or `spacegroup`, `spacegroupnumber`): the space group symbol (e.g. `Fm-3m`), despite the name
    - `pointgroup` (or `pg`, `pointgroupsymbol`, `pgsymbol`, `pointgroupnumber`): the point group symbol
      (e.g. `m-3m`)
    - `crystalsys` (or `crystalsystem`)
    - `elements` (or `elems`)
    - `periodictablerows` (or `ptrows`)
    - `periodictablegroups` (or `ptgroups`)

    The symmetry labels (`sgnum`, `pointgroup`, `crystalsys`) come from pymatgen's
    `SpacegroupAnalyzer` with `symprec=SYMPREC` (0.1 Å).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        bulk_dict: dict[str, Any],
        return_frac: float = 1.0,
        always_include_n_elements: list[int] | int | None = None,
        cols_to_keep: list | None = None,
        keep_splitlabel_cols: bool = False,
        write_data_checksums: bool = True,
        seed: int = 0,
    ) -> None:
        """MatFold class constructor.

        :param df: Pandas dataframe with the first column containing strings of either form `<structureid>` or
        `<structureid>:<structuretag>` (where <structureid> refers to a bulk ID and <structuretag> refers to
        an identifier of a derivative structure). It must not be empty, its index must be unique, and no
        column may be named like a split label column (`structureid`, `composition`, `chemsys`, `sgnum`,
        `pointgroup`, `crystalsys`, `elements`, `nelements`, `periodictablerows`,
        `periodictablegroups`), since MatFold adds those. All other
        columns are optional and may be retained specifying the `cols_to_keep` parameter described below. Columns may hold objects (e.g. pymatgen `Structure`s, ASE
        `Atoms` or numpy arrays): the DataFrames returned by `create_train_validation_test_splits` and
        `create_loo_split` hold the original objects, while the written CSV files hold their string form.
        :param bulk_dict: Dictionary containing <structureid> as keys and the corresponding bulk structure as
        values: a pymatgen `Structure`, an ASE `Atoms` (converted to a `Structure` from its cell, symbols and
        scaled positions; `ase` itself is not imported; its cell must have a nonzero volume) or a
        `Structure.as_dict()` dictionary. The keys must be strings.
        :param return_frac: The fraction of the unique bulk structures (`structureid`s, not rows) of `df`
        that is utilized during splitting, drawn at random with `seed`; all rows of a kept structure are kept.
        Must be larger than 0.0 and equal/less than 1.0 (=100%), and select at least one structure.
        :param always_include_n_elements: A list of number of elements for which the corresponding materials are
        always to be included in the dataset (for cases where `return_frac` < 1.0).
        :param cols_to_keep: List of columns to keep in the splits. If left `None`, then all columns of the
        original df are kept.
        :param keep_splitlabel_cols: Whether to keep the split label columns in the splits.
        :param write_data_checksums: Whether to write the checksums of the data in `df` and `bulk_dict` to json.
        The `df` checksum covers all values and the index; object cells are supported if they are pymatgen-like
        (`as_dict()`), ASE-like `Atoms` or numeric numpy arrays (hashed exactly, from a canonical byte form), and
        any other unhashable cell raises a `ValueError`. pymatgen objects are slow to hash, mostly in their own
        `as_dict()`: about 1 ms per 40-site `Structure` (~9 s for 10k rows); ASE `Atoms` take ~20 µs each. The
        `bulk_dict` checksum covers only its keys, so `from_json` accepts any of the value forms above, whichever
        was used to write the JSON. MatFold v2.0.0 changed the `bulk_dict` checksum (a separator after each key),
        so JSONs written before v2.0.0 fail its check in `from_json` under `enforce_checksums=True`.
        :param seed: Seed for selecting random subset of data and splits. Every random draw
        (the `return_frac` subsample and each split) uses its own generator seeded with `seed`;
        the global `random` and `np.random` streams are neither seeded nor used.
        """
        if len(df) == 0:
            raise ValueError("Error: `df` is empty.")
        if not df.index.is_unique:
            raise ValueError(
                "Error: The index of `df` has duplicate values; MatFold identifies rows by index. "
                "Use e.g. `df.reset_index(drop=True)`.",
            )
        clashing = [col for col in df.columns if col in SPLIT_LABEL_COLUMNS]
        if clashing:
            raise ValueError(
                f"Error: `df` has columns named like MatFold's split label columns, {clashing}, "
                "which MatFold would overwrite. Rename or drop them.",
            )
        self.serialized: dict = {"MatFold": f"v{__version__}"}
        self.serialized[_LIBRARY_VERSIONS_KEY] = {
            library: _installed_version(library) for library in _RECORDED_LIBRARIES
        }
        # Read once, so the symmetry labels and the JSON use the same value.
        symprec = data.SYMPREC
        self.serialized["symprec"] = symprec
        if write_data_checksums:
            self.serialized["data_checksums"] = [
                _df_checksum(df),
                _bulk_dict_checksum(bulk_dict),
            ]
        # Every parameter but `df` and `bulk_dict`, as passed (copies, so later changes to the
        # caller's objects don't reach the JSON).
        self.serialized["__init__"] = copy.deepcopy(
            {
                "return_frac": return_frac,
                "always_include_n_elements": always_include_n_elements,
                "cols_to_keep": cols_to_keep,
                "keep_splitlabel_cols": keep_splitlabel_cols,
                "write_data_checksums": write_data_checksums,
                "seed": seed,
            }
        )
        # `from_json` turns this off so that regenerating splits leaves its source JSON untouched.
        self._write_split_json = True

        self.return_frac = return_frac
        self.seed = seed
        if return_frac <= 0.0 or return_frac > 1.0:
            raise ValueError(
                "Error: `return_frac` needs to be greater than 0.0 and less or equal to 1.0",
            )

        always_include_n_elements = _as_list(always_include_n_elements)
        self.cols_to_keep = (
            list(df.columns) if cols_to_keep is None else list(cols_to_keep)
        )

        self.df = df.copy()
        if len(str(self.df.iloc[0, 0]).split(":")) <= 2:
            self.df["structureid"] = [val.split(":")[0] for val in self.df.iloc[:, 0]]
        else:
            raise ValueError(
                "Error: Materials tags should either be of form "
                "`<structureid>` or `<structureid>:<structuretag>`.",
            )

        unique_structures = set(self.df["structureid"])

        for us in unique_structures:
            if us not in bulk_dict:
                raise ValueError(f"Error: Structure {us} not in `bulk_dict` data.")

        structures = {
            id_: _to_structure(bulk_dict[id_], id_) for id_ in unique_structures
        }

        space_groups = {
            id_: SpacegroupAnalyzer(structures[id_], symprec=symprec)
            for id_ in unique_structures
        }

        self.df["composition"] = [
            str(structures[id_].composition.reduced_formula)
            for id_ in self.df["structureid"]
        ]

        self.df["chemsys"] = [
            str(structures[id_].composition.chemical_system)
            for id_ in self.df["structureid"]
        ]

        self.df["sgnum"] = [
            str(space_groups[id_].get_space_group_symbol())
            for id_ in self.df["structureid"]
        ]

        self.df["pointgroup"] = [
            str(space_groups[id_].get_point_group_symbol())
            for id_ in self.df["structureid"]
        ]

        self.df["crystalsys"] = [
            str(space_groups[id_].get_crystal_system())
            for id_ in self.df["structureid"]
        ]

        self.df["elements"] = [
            [
                str(element)
                for element in structures[id_].composition.get_el_amt_dict().keys()
            ]
            for id_ in self.df["structureid"]
        ]

        self.df["nelements"] = [
            len(structures[id_].composition.get_el_amt_dict().keys())
            for id_ in self.df["structureid"]
        ]

        self.df["periodictablerows"] = [
            sorted({f"row{el.row}" for el in structures[id_].composition.elements})
            for id_ in self.df["structureid"]
        ]

        self.df["periodictablegroups"] = [
            sorted({f"group{el.group}" for el in structures[id_].composition.elements})
            for id_ in self.df["structureid"]
        ]

        if keep_splitlabel_cols:
            self.cols_to_keep.extend(
                col for col in SPLIT_LABEL_COLUMNS if col not in self.cols_to_keep
            )

        if return_frac < 1.0:
            if len(always_include_n_elements) > 0:
                unique_nelements = set(
                    self.df[self.df["nelements"].isin(always_include_n_elements)][
                        "structureid"
                    ],
                )
                keep_possibilities = sorted(
                    set(
                        self.df[~self.df["nelements"].isin(always_include_n_elements)][
                            "structureid"
                        ],
                    ),
                )
                n_element_fraction = len(unique_nelements) / (
                    len(keep_possibilities) + len(unique_nelements)
                )
                if n_element_fraction < return_frac:
                    end_keep_index = int(
                        np.round(
                            (return_frac - n_element_fraction)
                            * len(keep_possibilities),
                            0,
                        ),
                    )
                    self._rng().shuffle(keep_possibilities)
                    selection = list(keep_possibilities[:end_keep_index]) + list(
                        unique_nelements,
                    )
                else:
                    raise ValueError(
                        "Error: Fraction of `always_include_n_elements` portion of the dataset is "
                        "larger than `return_frac`. Either increase `return_frac` or reduce number "
                        "of n elements to be included.",
                    )
            else:
                keep_possibilities = sorted(unique_structures)
                end_keep_index = int(np.round(return_frac * len(keep_possibilities), 0))
                self._rng().shuffle(keep_possibilities)
                selection = keep_possibilities[:end_keep_index]

            self.df = self.df[self.df["structureid"].isin(selection)]
            if len(self.df) == 0:
                raise ValueError(
                    f"Error: `return_frac` of {return_frac} selects no structures out of "
                    f"{len(unique_structures)}; increase `return_frac`.",
                )

        self.df["index"] = self.df.index

    def _rng(self) -> np.random.Generator:
        """Return a new random generator seeded with `self.seed`.

        Each random draw starts from its own generator, so a split depends only on `seed`, the
        inputs and the call's own parameters, not on earlier calls or the global RNG state.
        """
        return np.random.default_rng(self.seed)

    @classmethod
    def from_json(
        cls,
        df: pd.DataFrame,
        bulk_dict: dict[str, Any],
        json_file: str | os.PathLike,
        create_splits: bool = True,
        enforce_checksums: bool = True,
        write_base_str: str | None = None,
        output_dir: str | os.PathLike | None = None,
        verbose: bool | None = None,
    ) -> MatFold:
        """Reconstruct a `MatFold` class instance, along with its associated splits.

        Previously generated by the `create_nested_splits`, `create_train_validation_test_splits`,
        or `create_loo_split` methods. The same `df` and `bulk_dict` used during the original
        split creation must be provided to guarantee that the exact splits are regenerated.

        A split depends only on `seed`, the inputs and the call's own parameters, not on splits
        made before it on the same instance, so every JSON reproduces its own split. The
        library versions matter too: symmetry labels (`sgnum`, `pointgroup`, `crystalsys`) can
        change between pymatgen/spglib versions, and numpy does not promise the same random
        stream across versions. The JSON records them under `library_versions` (`pymatgen`,
        `pymatgen-core`, `spglib`, `numpy`). A `UserWarning` is issued when one of them differs
        from the installed version, when the JSON was written before MatFold v2.0.0 (its splits
        may differ; use the MatFold version that wrote it to regenerate them), and when it holds
        no `data_checksums` while `enforce_checksums` is `True` (then nothing is checked). The
        split-changing constants are recorded too: a warning is issued when the JSON's `symprec` differs from
        `MatFold.data.SYMPREC`, or, for a `create_train_validation_test_splits` JSON, its
        `greedy_fill_attempts` from `MatFold.labels.GREEDY_FILL_ATTEMPTS`.

        :param df: Pandas dataframe with the first column containing strings of either form
        `<structureid>` or `<structureid>:<structuretag>` (where <structureid> refers to a
        bulk ID and <structuretag> refers to an identifier of a derivative structure). All
        other columns are optional and may be retained specifying the `cols_to_keep` parameter
        described below. Columns may hold objects, as described in `MatFold.__init__`.
        :param bulk_dict: Dictionary containing <structureid> as keys and the corresponding
        bulk structure as values (a pymatgen `Structure`, an ASE `Atoms` or a
        `Structure.as_dict()` dictionary; it need not be the form used to write the JSON,
        since only the keys are checksummed).
        :param json_file: Location of JSON file that is created when MatFold is used to
        generate splits.
        :param create_splits: Whether to create splits with the same json settings. The split CSVs and
        summary are written; the split JSON is not, so `json_file` is never overwritten.
        :param enforce_checksums: If `True`, checksums of the provided `df` and `bulk_dict` are
        compared to the checksums stored in the json_file. If they do not match, an error is raised;
        a JSON written before MatFold v2.0.0 always fails the `bulk_dict` check, since v2.0.0
        changed that checksum.
        If the json_file holds no checksums, a warning is issued instead. If `False`, nothing is
        checked and no checksum warning is issued.
        :param write_base_str: Base string for writing split files.
        If not `None`, overwrites the value stored in the json_file.
        :param output_dir: Directory where split files are written to.
        If not `None`, overwrites the value stored in the json_file.
        :param verbose: If `True`, prints additional information during split creation.
        If not `None`, overwrites the value stored in the json_file.
        :return: MatFold class instance
        """
        with open(json_file) as f:
            serialized_dict = json.load(f)

        _warn_on_json_versions(serialized_dict, json_file)
        _warn_on_json_constants(serialized_dict, json_file, labels.GREEDY_FILL_ATTEMPTS)
        has_checksums = "data_checksums" in serialized_dict
        if enforce_checksums and not has_checksums:
            warnings.warn(
                f"MatFold JSON {json_file} holds no `data_checksums`, so `df` and `bulk_dict` "
                "cannot be checked against the data used to write it.",
                UserWarning,
                stacklevel=2,
            )

        serialized_dict["__init__"]["write_data_checksums"] = enforce_checksums
        mf = MatFold(df, bulk_dict, **serialized_dict["__init__"])
        if enforce_checksums and has_checksums:
            df_checksum, bd_checksum = mf.serialized["data_checksums"]
            if df_checksum != serialized_dict["data_checksums"][0]:
                raise ValueError(
                    f"Error. Data in `df` might be different to the data used during "
                    f"JSON file generation. The checksum is exact: if `df` was read from a CSV file, "
                    f'read it with `pd.read_csv(..., float_precision="round_trip")` so that floats '
                    f"are not changed in the last bit.\nChecksums original/current: "
                    f"{serialized_dict['data_checksums'][0]}/{df_checksum}",
                )
            if bd_checksum != serialized_dict["data_checksums"][1]:
                if _written_before_v2(serialized_dict):
                    raise ValueError(
                        f"Error. The `bulk_dict` checksum in {json_file} does not match: the JSON was "
                        f"written by MatFold {serialized_dict.get('MatFold', 'unknown')}, and MatFold "
                        "v2.0.0 changed the `bulk_dict` checksum (a separator after each key). Set "
                        "`enforce_checksums=False`, or install the MatFold version that wrote the JSON.\n"
                        f"Checksums original/current: {serialized_dict['data_checksums'][1]}/{bd_checksum}",
                    )
                raise ValueError(
                    "Error. Data in `bulk_dict` might be different to the data used during "
                    "JSON file generation (only keys are part of checksum, not the "
                    "structures themselves). "
                    f"Error can be ignored (set `enforce_checksums` to False) if new data "
                    f"was added without changing the old data.\n"
                    f"Checksums original/current: {serialized_dict['data_checksums'][1]}/{bd_checksum}",
                )

        if not create_splits:
            return mf

        if "split_function_called" in serialized_dict:
            if write_base_str is not None:
                serialized_dict["split_parameters"]["write_base_str"] = write_base_str
            if output_dir is not None:
                serialized_dict["split_parameters"]["output_dir"] = output_dir
            if verbose is not None:
                serialized_dict["split_parameters"]["verbose"] = verbose
            split_functions = {
                "create_nested_splits": mf.create_nested_splits,
                "create_loo_split": mf.create_loo_split,
                "create_train_validation_test_splits": mf.create_train_validation_test_splits,
            }
            if serialized_dict["split_function_called"] not in split_functions:
                raise ValueError(
                    f"Function {serialized_dict['split_function_called']} does not exist in MatFold.",
                )
            # Write the CSVs and summary, but not the split JSON: the source JSON stays untouched.
            mf._write_split_json = False
            try:
                split_functions[serialized_dict["split_function_called"]](
                    **serialized_dict["split_parameters"]
                )
            finally:
                mf._write_split_json = True
        return mf

    def split_statistics(self, split_type: str) -> dict[Any, float]:
        """Analyze statistics for splits of `split_type`.

        :param split_type: String specifying the splitting type.
        :return: Dictionary with keys of unique split labels (of the label's own type, e.g. `int`
        for `index`), sorted, and the fraction of materials holding each label in the entire dataset.
        """
        split_type = _canonical_split_type(split_type)
        values = self.df[split_type]
        if split_type in MULTI_LABEL_SPLIT_TYPES:
            # Count each label once per material.
            values = values.map(lambda row: list(dict.fromkeys(row))).explode()
        counts = values.value_counts()
        return {label: int(n) / len(self.df) for label, n in sorted(counts.items())}

    def create_train_validation_test_splits(
        self,
        split_type_validation: str,
        split_type_test: str,
        train_fraction: float | None = None,
        validation_fraction: float | None = None,
        test_fraction: float | None = None,
        fraction_tolerance: float = 0.05,
        keep_n_elements_in_train: list[int] | int | None = None,
        default_train: list[str] | None = None,
        default_validation: list[str] | None = None,
        default_test: list[str] | None = None,
        n_validation_min: int = 1,
        n_test_min: int = 1,
        write_base_str: str = "mf",
        output_dir: str | os.PathLike | None = None,
        verbose: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
        """Create train, validation, and test splits based on two specified split types.

        The test labels (of `split_type_test`) are chosen first, then the validation labels
        (of `split_type_validation`) from the rest, each by a seeded greedy random fill: the
        labels are shuffled and walked once, and a label is held out if it keeps the held-out
        fraction within `test_fraction + fraction_tolerance` and either fewer than `n_test_min`
        labels are held out yet or it brings the fraction closer to the target. If no fill
        meets the target and `n_test_min` after `GREEDY_FILL_ATTEMPTS` reshuffles, single-label
        split types try a fill that starts from the `n_test_min` smallest labels, and then a
        combination search with a budget of `SEARCH_CHECK_BUDGET` checks runs; a `ValueError`
        is raised if it finds nothing. The summary JSON records the method used
        (`split_method_trainval_test`, `split_method_train_val`: `"greedy"`, `"smallest_first"`
        or `"search"`).

        Every material holding a held-out label goes to that set, so no train (or validation)
        material holds a test label, except for materials kept in train by
        `keep_n_elements_in_train` (counted in the summary as
        `n_keep_n_elements_in_train_with_test_label` and
        `n_keep_n_elements_in_train_with_validation_label`). Any label may be held out, including
        frequent ones that fit under the target. The resulting fractions are centered on the
        targets; when `n_test_min` (or `n_validation_min`) binds for element-type splits, they
        tend to lie above them, as every held-out element sends all materials holding it to
        that set.

        :param split_type_validation: String specifying the splitting type for the validation set.
        :param split_type_test: String specifying the splitting type for the test set.
        :param train_fraction: Fraction of the dataset to be used for training. If omitted, the rest
        after the validation and test fractions.
        :param validation_fraction: Fraction of the dataset to be used for validation. If omitted, the
        rest after the train and test fractions (0.0 if `train_fraction` is omitted too).
        :param test_fraction: Fraction of the dataset to be used for testing.
        :param fraction_tolerance: Allowed absolute deviation of the test fraction (of the whole data set) from
        `test_fraction`, and of the validation fraction of the train+validation data from
        `validation_fraction / (train_fraction + validation_fraction)`. The train fraction is not checked
        separately, so it can miss `train_fraction` by more than the tolerance.
        :param keep_n_elements_in_train: List of number of elements for which the corresponding materials are kept
        in the train set by default. For example, '2' will keep all binaries in the training set, even those
        holding a test or validation label.
        :param default_train: List of split labels which are put in the train set by default.
        :param default_validation: List of split labels which are put in the validation set by default.
        :param default_test: List of split labels which are put in the test set by default.
        Each `default_*` parameter also accepts a single label instead of a list.
        A `ValueError` is raised if a label is in more than one of `default_train`, `default_validation`
        and `default_test`, or if a material kept in train by `keep_n_elements_in_train` holds a
        `default_validation` or `default_test` label. A `UserWarning` is issued for `default_*` labels
        that no material holds (e.g. `default_test=[225]` for `sgnum`, whose labels are symbols such as
        `Fm-3m`); they have no effect.
        :param n_validation_min: Minimum number of labels in the validation set.
        :param n_test_min: Minimum number of labels in the test set.
        :param write_base_str: Beginning string of generated file names of the written splits.
        :param output_dir: Directory where the files are written to.
        :param verbose: Whether to print detailed information during execution.
        :return: Tuple containing train, validation, and test DataFrames.
        They hold the `cols_to_keep` columns and the original objects of `df` (the CSV files
        hold their string form).
        Validation DataFrame may be None if `validation_fraction` is 0.

        The split depends only on `seed`, the inputs and this call's parameters, not on earlier
        calls; `from_json` on the JSON written here reproduces it (with the same pymatgen and
        spglib versions, which determine the symmetry labels, and numpy version, which determines
        the random draws). The JSON is written last, only if
        the split succeeds.
        """
        if output_dir is None:
            output_dir = os.getcwd()
        default_train = _as_list(default_train)
        default_validation = _as_list(default_validation)
        default_test = _as_list(default_test)
        keep_n_elements_in_train = _as_list(keep_n_elements_in_train)

        for st in [split_type_validation, split_type_test]:
            _validate_inputs(self.df, None, None, st, keep_n_elements_in_train)
        split_type_validation = _canonical_split_type(split_type_validation)
        split_type_test = _canonical_split_type(split_type_test)

        trainf, valf, testf = _validate_train_validation_test_fractions(
            train_fraction, validation_fraction, test_fraction
        )
        _check_default_labels_disjoint(
            default_train=default_train,
            default_validation=default_validation,
            default_test=default_test,
        )
        _check_kept_hold_no_default_label(
            self.df,
            keep_n_elements_in_train,
            split_type_test,
            default_test,
            "default_test",
        )
        _check_kept_hold_no_default_label(
            self.df,
            keep_n_elements_in_train,
            split_type_validation,
            default_validation,
            "default_validation",
        )
        # `default_train` labels apply to both steps (test, then validation split type).
        for parameter_name, default_labels, split_types in [
            ("default_train", default_train, {split_type_test, split_type_validation}),
            ("default_validation", default_validation, {split_type_validation}),
            ("default_test", default_test, {split_type_test}),
        ]:
            _warn_on_absent_labels(
                self.df, default_labels, sorted(split_types), parameter_name
            )

        path_base = _split_path(
            output_dir,
            write_base_str,
            f"{split_type_validation}-val_{split_type_test}-test_{trainf}-{valf}-{testf}",
        )
        serialized, serialized_text = self._serialize_call(
            "create_train_validation_test_splits",
            {
                "split_type_validation": split_type_validation,
                "split_type_test": split_type_test,
                "train_fraction": train_fraction,
                "validation_fraction": validation_fraction,
                "test_fraction": test_fraction,
                "fraction_tolerance": fraction_tolerance,
                "keep_n_elements_in_train": keep_n_elements_in_train,
                "default_train": default_train,
                "default_validation": default_validation,
                "default_test": default_test,
                "n_validation_min": n_validation_min,
                "n_test_min": n_test_min,
                "write_base_str": write_base_str,
                "output_dir": output_dir,
                "verbose": verbose,
            },
        )

        # One generator for both steps (trainval/test, then train/val) of this call.
        rng = self._rng()
        (
            trainval_df,
            test_df,
            trainval_labels,
            test_labels,
            split_method_trainval_test,
        ) = self._create_train_test_splits(
            None,
            split_type_test,
            trainf + valf,
            testf,
            fraction_tolerance=fraction_tolerance,
            keep_n_elements_in_train=keep_n_elements_in_train,
            default_train=default_train + default_validation,
            default_test=default_test,
            n_test_min=n_test_min,
            verbose=verbose,
            rng=rng,
        )

        if np.isclose(valf, 0.0):
            _check_split_dfs(self.df, [trainval_df, test_df], verbose=verbose)
            train_df = trainval_df.copy()
            train_labels = trainval_labels.copy()
            val_df = None
            split_method_train_val = None
            val_labels = []
        else:
            train_df, val_df, train_labels, val_labels, split_method_train_val = (
                self._create_train_test_splits(
                    trainval_df,
                    split_type_validation,
                    trainf / (trainf + valf),
                    valf / (trainf + valf),
                    fraction_tolerance=fraction_tolerance,
                    keep_n_elements_in_train=keep_n_elements_in_train,
                    default_train=default_train,
                    default_test=default_validation,
                    n_test_min=n_validation_min,
                    verbose=verbose,
                    rng=rng,
                )
            )

            _check_split_dfs(self.df, [train_df, val_df, test_df], verbose=verbose)
        # Train/val materials kept by `keep_n_elements_in_train` despite holding a test label.
        n_kept_with_test_label = int(
            (
                trainval_df["nelements"].isin(keep_n_elements_in_train)
                & _has_any_label(
                    trainval_df, split_type_test, test_labels + default_test
                )
            ).sum()
        )
        # Train materials kept by `keep_n_elements_in_train` despite holding a validation label.
        n_kept_with_validation_label = (
            int(
                (
                    train_df["nelements"].isin(keep_n_elements_in_train)
                    & _has_any_label(
                        train_df, split_type_validation, val_labels + default_validation
                    )
                ).sum()
            )
            if val_df is not None
            else 0
        )
        summary = {
            "create_train_validation_test_splits": {
                "split_type_validation": split_type_validation,
                "split_type_test": split_type_test,
                "train_fraction": trainf,
                "validation_fraction": valf,
                "test_fraction": testf,
                "fraction_tolerance": fraction_tolerance,
                "keep_n_elements_in_train": keep_n_elements_in_train,
                "default_train": default_train,
                "default_validation": default_validation,
                "default_test": default_test,
                "n_validation_min": n_validation_min,
                "n_test_min": n_test_min,
            },
            "train_fraction_actual": len(train_df) / len(self.df),
            "validation_fraction_actual": len(val_df) / len(self.df)
            if val_df is not None
            else 0.0,
            "test_fraction_actual": len(test_df) / len(self.df),
            "n_train": len(train_df),
            "n_validation": len(val_df) if val_df is not None else 0,
            "n_test": len(test_df),
            "split_method_trainval_test": split_method_trainval_test,
            "split_method_train_val": split_method_train_val,
            "n_keep_n_elements_in_train_with_test_label": n_kept_with_test_label,
            "n_keep_n_elements_in_train_with_validation_label": n_kept_with_validation_label,
            "n_train_set_labels": len(train_labels),
            "n_validation_set_labels": len(val_labels),
            "n_trainvalidation_set_labels": len(trainval_labels),
            "n_test_set_labels": len(test_labels),
            "train_set_labels": train_labels,
            "validation_set_labels": val_labels,
            "trainvalidation_set_labels": trainval_labels,
            "test_set_labels": test_labels,
        }

        summary_text = json.dumps(summary, indent=4, default=_json_param_default)
        with open(f"{path_base}.summary.json", "w") as summary_file:
            summary_file.write(summary_text)

        train_df = train_df.loc[:, self.cols_to_keep]
        train_df.to_csv(f"{path_base}.train.csv", header=True, index=False)
        if val_df is not None:
            val_df = val_df.loc[:, self.cols_to_keep]
            val_df.to_csv(f"{path_base}.validation.csv", header=True, index=False)
        test_df = test_df.loc[:, self.cols_to_keep]
        test_df.to_csv(f"{path_base}.test.csv", header=True, index=False)
        self._save_serialized(serialized, serialized_text, f"{path_base}.json")
        return train_df, val_df, test_df

    def _create_train_test_splits(
        self,
        df: pd.DataFrame | None,
        split_type: str,
        train_fraction: float,
        test_fraction: float,
        fraction_tolerance: float,
        keep_n_elements_in_train: list[int],
        default_train: list[str],
        default_test: list[str],
        n_test_min: int = 1,
        verbose: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], str]:
        """Create train and test splits based on the specified split type.

        The test labels are chosen by `_select_test_labels` (greedy random fill, a smallest-first
        fill for single-label types, then a budgeted combination search). A material goes to test if it holds any test label
        (or `default_test` label), and to train otherwise. Materials kept by
        `keep_n_elements_in_train` stay in train even if they hold a test label; any other
        train material holding one raises a `ValueError`.

        :param df: DataFrame to split. If None, then self.df is used.
        :param split_type: String specifying the splitting type.
        :param train_fraction: Fraction of the dataset to use for training.
        :param test_fraction: Fraction of the dataset to use for testing.
        :param fraction_tolerance: Allowed absolute deviation of the test fraction from `test_fraction`.
        :param keep_n_elements_in_train: List of number of elements for which the corresponding materials are kept
        in the train set by default. For example, '2' will keep all binaries in the training set.
        :param default_train: List of split labels which are put in the train set by default.
        :param default_test: List of split labels which are put in the test set by default.
        :param n_test_min: Minimum number of labels in the test set.
        :param verbose: Whether to print detailed information during execution.
        :param rng: Random generator for the label selection. If None, a new one seeded with
        `self.seed` is used.
        :return: Tuple containing train and test DataFrames, train and test set labels, and the
        label selection method (`"greedy"`, `"smallest_first"` or `"search"`).
        """
        if df is None:
            df = self.df.copy()
        if rng is None:
            rng = self._rng()

        default_train_indices_nelements = _kept_indices(df, keep_n_elements_in_train)

        default_train_indices_splits = _get_split_set_indices(
            df, default_train, [], split_type, all_must_be_in_split_set=True
        )
        default_train_indices = list(
            set(default_train_indices_nelements + default_train_indices_splits)
        )

        default_test_indices = _get_split_set_indices(
            df, default_test, [], split_type, all_must_be_in_split_set=False
        )

        split_possibilities_all = _get_unique_split_possibilities(
            df,
            keep_n_elements_in_train,
            split_type,
        )

        split_possibilities = [
            sp
            for sp in split_possibilities_all
            if sp not in default_train + default_test
        ]

        default_train_fraction = len(default_train_indices) / len(df.index)
        default_test_fraction = len(default_test_indices) / len(df.index)

        if default_train_fraction > train_fraction:
            raise ValueError(
                f"Error. Default training set fraction ({default_train_fraction}) based on specified "
                f"`keep_n_elements_in_train` and `default_train` is larger than requested training set size ({train_fraction})."
            )

        if default_test_fraction > test_fraction:
            raise ValueError(
                f"Error. Default test set fraction ({default_test_fraction}) based on specified "
                f"`default_test` is larger than requested test set size ({test_fraction})."
            )

        coverage = _LabelCoverage(
            df,
            split_type,
            split_possibilities,
            set(default_train_indices) | set(default_test_indices),
        )
        chosen, split_method = _select_test_labels(
            coverage,
            n_default_test=len(default_test_indices),
            n_total=len(df.index),
            test_fraction=test_fraction,
            fraction_tolerance=fraction_tolerance,
            n_test_min=n_test_min,
            rng=rng,
        )
        chosen_set = set(chosen)
        test_set = [split_possibilities[i] for i in sorted(chosen_set)]
        train_set = [
            sp for i, sp in enumerate(split_possibilities) if i not in chosen_set
        ]

        # `default_train` labels count as train labels, so a material holding one next to
        # unchosen candidates (multi-label types) goes to train.
        train_indices, test_indices = _get_train_test_indices(
            df,
            train_set + default_train,
            test_set,
            default_train_indices,
            default_test_indices,
            split_type,
        )

        if verbose:
            print(
                f"_create_train_test_splits: "
                f"{split_type=}, {train_fraction=}, {test_fraction=}, {split_method=}\n"
                f"{len(default_train_indices)=} ({len(default_train_indices)/len(df)=:.3f}),\n"
                f"{len(default_test_indices)=} ({len(default_test_indices)/len(df)=:.3f}),\n"
                f"{len(train_indices)=} ({len(train_indices)/len(df)=:.3f}),\n"
                f"{len(test_indices)=} ({len(test_indices)/len(df)=:.3f})",
                flush=True,
            )
        if (
            len(train_indices + default_train_indices) == 0
            or len(test_indices + default_test_indices) == 0
        ):
            raise ValueError(
                f"Error. Either train (len={len(train_indices + default_train_indices)}) or test "
                f"(len={len(test_indices + default_test_indices)}) set is empty and split cannot be created.",
            )

        train_df, test_df = _create_and_save_split_dfs(
            df,
            train_indices,
            test_indices,
            default_train_indices,
            default_test_indices,
            self.cols_to_keep,
            None,
        )
        _check_split_dfs(df, [train_df, test_df], verbose=verbose)
        _check_no_label_leak(
            train_df, split_type, test_set + default_test, keep_n_elements_in_train
        )
        if verbose:
            print(f"{len(train_df)/len(df)=:.3f}, {len(test_df)/len(df)=:.3f}")
        return train_df, test_df, train_set, test_set, split_method

    def create_nested_splits(
        self,
        split_type: str,
        n_inner_splits: int = 10,
        n_outer_splits: int = 10,
        fraction_upper_limit: float = 1.0,
        fraction_lower_limit: float = 0.0,
        keep_n_elements_in_train: list[int] | int | None = None,
        min_train_test_factor: float | None = None,
        inner_equals_outer_split_strategy: bool = True,
        write_base_str: str = "mf",
        output_dir: str | os.PathLike | None = None,
        verbose: bool = False,
    ) -> None:
        """Create splits based on `split_type`, `n_inner_splits`, `n_outer_splits` among other specifications.

        The splits are saved in `output_dir` as csv files named
        `<write_base_str>.<split_type>.k<i>_outer.<train/test>.csv` and
        `<write_base_str>.<split_type>.k<i>_outer.l<j>_inner.<train/test>.csv` for all outer (index `<i>`) and inner
        splits (index `<j>`), respectively. Additionally, a summary of the created splits is saved as
        `<write_base_str>.<split_type>.summary.k<n_outer_splits>.l<n_inner_splits>.<self.return_frac>.csv`.
        Lastly, a JSON file is saved that stores all relevant class and function variables to recreate the splits
        utilizing the class function `from_json` and is named `<write_base_str>.<split_type>.json`. It is
        written last, only if all splits succeed.

        :param split_type: String specifying the splitting type.
        :param n_inner_splits: Number of inner splits (for nested k-fold); if set to 0, then `n_inner_splits` is set
        equal to the number of inner test possibilities of each outer fold (i.e., each inner test set holds one
        possibility out for all possible options; the summary file name then holds `l0`).
        :param n_outer_splits: Number of outer splits (k-fold); if set to 0, then `n_outer_splits` is set equal to the
        number of test possibilities (i.e., each outer test set holds one possibility out for all possible options).
        :param fraction_upper_limit: If a split possibility is represented in the dataset with a fraction above
        this limit then the corresponding indices will be forced to be in the training set by default.
        :param fraction_lower_limit: If a split possibility is represented in the dataset with a fraction below
        this limit then the corresponding indices will be forced to be in the training set by default.
        It must not be larger than `fraction_upper_limit`.
        :param keep_n_elements_in_train: List of number of elements for which the corresponding materials are kept
        in the train set by default (i.e., not k-folded). For example, '2' will keep all binaries in the training set.
        :param min_train_test_factor: Minimum factor that the training set needs to be
        larger (for factors greater than 1.0) than the test set.
        :param inner_equals_outer_split_strategy: If true, then the inner splitting strategy used is equal to
        the outer splitting strategy, if false, then inner splitting strategy is random (by index).
        :param write_base_str: Beginning string of csv file names of the written splits
        :param output_dir: Directory where the splits are written to.
        :param verbose: Whether to print out details during code execution.
        :return: None. The splits are only written as CSV files, which hold the string form of any
        objects in `df` (unlike `create_train_validation_test_splits` and `create_loo_split`,
        which also return DataFrames holding the original objects).

        The splits depend only on `seed`, the inputs and this call's parameters, not on earlier
        calls; `from_json` on the JSON written here reproduces them (with the same pymatgen and
        spglib versions, which determine the symmetry labels, and numpy version, which determines
        the random draws).
        """
        if output_dir is None:
            output_dir = os.getcwd()
        keep_n_elements_in_train = _as_list(keep_n_elements_in_train)

        _validate_inputs(
            self.df,
            fraction_upper_limit,
            fraction_lower_limit,
            split_type,
            keep_n_elements_in_train,
        )
        split_type = _canonical_split_type(split_type)

        serialized, serialized_text = self._serialize_call(
            "create_nested_splits",
            {
                "split_type": split_type,
                "n_inner_splits": n_inner_splits,
                "n_outer_splits": n_outer_splits,
                "fraction_upper_limit": fraction_upper_limit,
                "fraction_lower_limit": fraction_lower_limit,
                "keep_n_elements_in_train": keep_n_elements_in_train,
                "min_train_test_factor": min_train_test_factor,
                "inner_equals_outer_split_strategy": inner_equals_outer_split_strategy,
                "write_base_str": write_base_str,
                "output_dir": output_dir,
                "verbose": verbose,
            },
        )

        default_train_indices = _kept_indices(self.df, keep_n_elements_in_train)
        split_possibilities = _get_unique_split_possibilities(
            self.df,
            keep_n_elements_in_train,
            split_type,
        )

        # Labels with a fraction outside [`fraction_lower_limit`, `fraction_upper_limit`] are never
        # test labels; their materials stay in train.
        remove_from_test_dict = {
            k: round(v, 3)
            for k, v in self.split_statistics(split_type).items()
            if v > fraction_upper_limit or v < fraction_lower_limit
        }
        remove_from_test = list(remove_from_test_dict.keys())
        if verbose:
            print(
                f"The following instances will be removed from possible test sets, as their fraction in the dataset "
                f"was higher than {fraction_upper_limit} or "
                f"lower than {fraction_lower_limit}: {remove_from_test_dict}.",
            )
        # A label held only by `keep_n_elements_in_train` materials is not a split possibility.
        remove_from_test_set = set(remove_from_test)
        split_possibilities = [
            sp for sp in split_possibilities if sp not in remove_from_test_set
        ]
        if split_type in MULTI_LABEL_SPLIT_TYPES:
            default_train_elements = remove_from_test.copy()
        else:
            add_train_indices = []
            for r in remove_from_test_set:
                add_train_indices.extend(list(self.df[self.df[split_type] == r].index))
            default_train_indices = list(set(default_train_indices + add_train_indices))
            default_train_elements = []

        if n_outer_splits == 0:
            n_outer_splits = len(split_possibilities)

        if len(split_possibilities) < n_outer_splits:
            raise ValueError(
                f"Error: `n_outer_splits`, {n_outer_splits}, is larger than available "
                f"`split_possibilities`, {len(split_possibilities)} "
                f"for splitting strategy {split_type} and `fraction_lower_limit` / `fraction_upper_limit` "
                f"of {fraction_lower_limit} / {fraction_upper_limit}.",
            )

        if verbose:
            if split_type in MULTI_LABEL_SPLIT_TYPES:
                print(
                    f"Default train {split_type} ({len(default_train_elements)}): {default_train_elements}",
                )
            print(
                f"Default train indices ({len(default_train_indices)}): ",
                default_train_indices,
            )
            print(f"Possible test examples: {split_possibilities}")
        if n_outer_splits <= 1:
            raise ValueError("Error: `n_outer_splits` needs to be greater than 1.")
        kf_outer = _KFold(n_splits=n_outer_splits, random_state=self.seed, shuffle=True)

        # Rows `n`, `l` (-1 for an outer fold), train and test labels, sizes and comment.
        summary_rows: list[list] = []
        fold_args = {
            "split_type": split_type,
            "default_train_elements": default_train_elements,
            "default_train_indices": default_train_indices,
            "min_train_test_factor": min_train_test_factor,
            "summary_rows": summary_rows,
            "verbose": verbose,
        }
        for i, (outer_train_positions, outer_test_positions) in enumerate(
            kf_outer.split(split_possibilities)
        ):
            outer = self._nested_label_fold(
                split_possibilities,
                outer_train_positions,
                outer_test_positions,
                fold=(i, -1),
                path_base=_split_path(
                    output_dir, write_base_str, split_type, f"k{i}_outer"
                ),
                **fold_args,
            )
            if outer is None:
                continue
            outer_train_set, outer_train_indices, outer_test_df = outer

            inner_split_possibilities = [
                split
                for split in outer_train_set
                if split not in default_train_elements
            ]
            # `n_inner_splits=0`: leave one label out per inner fold, counted for each outer fold.
            n_inner = (
                len(inner_split_possibilities)
                if n_inner_splits == 0
                else n_inner_splits
            )
            if n_inner <= 1:
                continue
            kf_inner = _KFold(n_splits=n_inner, random_state=self.seed, shuffle=True)

            if inner_equals_outer_split_strategy:
                if len(inner_split_possibilities) < n_inner:
                    raise ValueError(
                        f"Error: `n_inner_splits`, {n_inner}, is larger than available "
                        f"`split_possibilities` of the inner train set, {len(inner_split_possibilities)} "
                        f"for splitting strategy {split_type}, `fraction_lower_limit` / `fraction_upper_limit` "
                        f"of {fraction_lower_limit} / {fraction_upper_limit}, and `n_outer_splits` of "
                        f"{n_outer_splits}.",
                    )
                for j, (inner_train_positions, inner_test_positions) in enumerate(
                    kf_inner.split(inner_split_possibilities)
                ):
                    self._nested_label_fold(
                        inner_split_possibilities,
                        inner_train_positions,
                        inner_test_positions,
                        fold=(i, j),
                        path_base=_split_path(
                            output_dir,
                            write_base_str,
                            split_type,
                            f"k{i}_outer",
                            f"l{j}_inner",
                        ),
                        outer_test_df=outer_test_df,
                        **fold_args,
                    )
            else:
                for j, (train_inner_index_index, test_inner_index_index) in enumerate(
                    kf_inner.split(outer_train_indices),
                ):
                    if verbose:
                        print(f"Splitting inner {j!s}")
                    train_inner_index = np.take(
                        outer_train_indices, train_inner_index_index
                    )
                    test_inner_index = np.take(
                        outer_train_indices, test_inner_index_index
                    )
                    inner_train_df, inner_test_df = _create_and_save_split_dfs(
                        self.df,
                        default_train_indices + list(train_inner_index),
                        test_inner_index,
                        [],
                        [],
                        self.cols_to_keep,
                        _split_path(
                            output_dir,
                            write_base_str,
                            split_type,
                            f"k{i}_outer",
                            f"l{j}_inner",
                        ),
                    )
                    _check_split_dfs(
                        self.df,
                        [outer_test_df, inner_train_df, inner_test_df],
                        verbose=verbose,
                    )

        summary_outer_splits = pd.DataFrame(
            summary_rows,
            columns=["n", "l", "train", "test", "ntrain", "ntest", "comment"],
            index=range(1, len(summary_rows) + 1),
        )
        summary_outer_splits.to_csv(
            _split_path(
                output_dir,
                write_base_str,
                split_type,
                "summary",
                f"k{n_outer_splits}",
                f"l{n_inner_splits}",
                f"{self.return_frac}.csv",
            ),
        )
        self._save_serialized(
            serialized,
            serialized_text,
            _split_path(output_dir, write_base_str, split_type, "json"),
        )

    def _nested_label_fold(
        self,
        possibilities: list,
        train_positions: np.ndarray,
        test_positions: np.ndarray,
        split_type: str,
        default_train_elements: list,
        default_train_indices: list,
        min_train_test_factor: float | None,
        fold: tuple[int, int],
        path_base: str,
        summary_rows: list[list],
        verbose: bool,
        outer_test_df: pd.DataFrame | None = None,
    ) -> tuple[list, list, pd.DataFrame] | None:
        """Make one label fold of `create_nested_splits`: an outer fold, or an inner one if `outer_test_df` is given.

        The fold's test labels are the `possibilities` at `test_positions`; its train labels those at
        `train_positions` plus `default_train_elements`. An inner fold's test set leaves out the outer test
        materials. A fold that fails `_check_split_indices_passed` writes no files. Either way, the fold is
        appended to `summary_rows`.

        :param fold: Outer and inner fold numbers (-1 for an outer fold).
        :param path_base: Path of the fold's CSV files, without the `.train.csv` / `.test.csv` ending.
        :return: The fold's train labels, train indices (without `default_train_indices`) and test DataFrame,
        or `None` if the fold failed the check.
        """
        train_set = sorted(
            set(
                np.take(possibilities, train_positions).tolist()
                + default_train_elements
            )
        )
        test_set = np.take(possibilities, test_positions).tolist()
        i, j = fold
        if verbose:
            fold_name = f"k{i}" if j < 0 else f"k{i}, i{j}"
            print(
                f"\nSplitting: {fold_name}, {'-'.join(sorted(test_set)) if split_type == 'elements' else ''}"
            )
            print(train_set)
            print(test_set)

        train_indices, test_indices = _get_train_test_indices(
            self.df, train_set, test_set, default_train_indices, [], split_type
        )
        if outer_test_df is not None:
            outer_test_indices = set(outer_test_df.index)
            test_indices = [
                ind for ind in test_indices if ind not in outer_test_indices
            ]

        if not _check_split_indices_passed(
            train_indices + default_train_indices, test_indices, min_train_test_factor
        ):
            summary_rows.append(
                [
                    i,
                    j,
                    train_set,
                    test_set,
                    len(train_indices) + len(default_train_indices),
                    len(test_indices),
                    f"split check failed - factor = {min_train_test_factor}",
                ]
            )
            return None

        train_df, test_df = _create_and_save_split_dfs(
            self.df,
            train_indices,
            test_indices,
            default_train_indices,
            [],
            self.cols_to_keep,
            path_base,
        )
        _check_split_dfs(
            self.df,
            [train_df, test_df]
            if outer_test_df is None
            else [outer_test_df, train_df, test_df],
            verbose=verbose,
        )
        summary_rows.append(
            [i, j, train_set, test_set, len(train_df), len(test_df), "split successful"]
        )
        return train_set, train_indices, test_df

    def create_loo_split(
        self,
        split_type: str,
        loo_label: str,
        keep_n_elements_in_train: list[int] | int | None = None,
        write_base_str: str = "mf",
        output_dir: str | os.PathLike | None = None,
        verbose: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Create leave-one-out split based on `split_type`, specified `loo_label` and `keep_n_elements_in_train`.

        The splits are saved in `output_dir` as csv files named
        `<write_base_str>.<split_type>.loo.<loo_label>.<train/test>.csv`. Additionally, a summary of the created split
        is saved as `<write_base_str>.<split_type>.summary.loo.<loo_label>.<self.return_frac>.csv`.
        Lastly, a JSON file is saved that stores all relevant class and function variables to recreate the splits
        utilizing the class function `from_json` and is named `<write_base_str>.<split_type>.loo.<loo_label>.json`
        (written last, only if the split succeeds). A "/" in `loo_label` (e.g. point group `2/m`) becomes "_" in
        all file names.

        :param split_type: String specifying the splitting type.
        :param loo_label: Label specifying which single option is to be left out (i.e., constitute the test set).
        This label must be a valid option for the specified `split_type`.
        :param keep_n_elements_in_train: List of number of elements for which the corresponding materials are kept
        in the train set by default (i.e., not k-folded). For example, '2' will keep all binaries in the training set.
        :param write_base_str: Beginning string of csv file names of the written splits
        :param output_dir: Directory where the splits are written to.
        :param verbose: Whether to print out details during code execution.
        :return: Tuple of the train and test DataFrames (with the `cols_to_keep` columns), holding the original
        objects of `df` (the CSV files hold their string form).

        The split draws no random numbers; it depends only on the inputs (including the
        `return_frac` subsample, which depends on `seed`) and this call's parameters. `from_json`
        on the JSON written here reproduces it (with the same pymatgen and spglib versions,
        which determine the symmetry labels).
        """
        if output_dir is None:
            output_dir = os.getcwd()
        keep_n_elements_in_train = _as_list(keep_n_elements_in_train)

        _validate_inputs(self.df, None, None, split_type, keep_n_elements_in_train)
        split_type = _canonical_split_type(split_type)

        serialized, serialized_text = self._serialize_call(
            "create_loo_split",
            {
                "split_type": split_type,
                "loo_label": loo_label,
                "keep_n_elements_in_train": keep_n_elements_in_train,
                "write_base_str": write_base_str,
                "output_dir": output_dir,
                "verbose": verbose,
            },
        )
        # The label in file names, with "/" (e.g. point group `2/m`) replaced.
        loo_label_path = str(loo_label).replace("/", "_")

        default_train_indices = _kept_indices(self.df, keep_n_elements_in_train)
        split_possibilities = _get_unique_split_possibilities(
            self.df,
            keep_n_elements_in_train,
            split_type,
        )

        if loo_label not in split_possibilities:
            raise ValueError(
                f"Error. LOO label ({loo_label}) is not in `split_possibilities` of type {split_type}.",
            )

        summary_loo_split = pd.DataFrame(
            columns=["n", "l", "train", "test", "ntrain", "ntest", "comment"],
        )

        train_set = [sp for sp in split_possibilities if sp != loo_label]
        test_set = [loo_label]

        train_indices, test_indices = _get_train_test_indices(
            self.df,
            train_set,
            test_set,
            default_train_indices,
            [],
            split_type,
        )

        if len(train_indices + default_train_indices) == 0 or len(test_indices) == 0:
            raise ValueError(
                f"Error. Either train (len={len(train_indices + default_train_indices)}) or test "
                f"(len={len(test_indices)}) set is empty and split cannot be created.",
            )

        path_base = _split_path(
            output_dir, write_base_str, split_type, "loo", loo_label_path
        )
        train_df, test_df = _create_and_save_split_dfs(
            self.df,
            train_indices,
            test_indices,
            default_train_indices,
            [],
            self.cols_to_keep,
            path_base,
        )
        _check_split_dfs(self.df, [train_df, test_df], verbose=verbose)

        summary_loo_split.loc[len(summary_loo_split.index) + 1, :] = [
            0,
            0,
            train_set,
            test_set,
            len(train_df),
            len(test_df),
            "loo split",
        ]

        summary_loo_split.to_csv(
            _split_path(
                output_dir,
                write_base_str,
                split_type,
                "summary",
                "loo",
                loo_label_path,
                f"{self.return_frac}.csv",
            ),
        )
        self._save_serialized(serialized, serialized_text, f"{path_base}.json")
        return train_df.loc[:, self.cols_to_keep], test_df.loc[:, self.cols_to_keep]

    def _serialize_call(
        self, split_function: str, split_parameters: dict
    ) -> tuple[dict, str]:
        """Return the serialized state with a split method's name and parameters, and its JSON text.

        `split_parameters` must hold every parameter of `split_function` (`from_json` calls it
        with them), in signature order. They are deep-copied, so later changes to the caller's
        objects don't reach the JSON. The text is made here, before the split runs, so an
        unserializable parameter raises before any file is written. Paths become strings and
        numpy scalars Python numbers. A train/validation/test split also records
        `GREEDY_FILL_ATTEMPTS` as it is now, since it is read at split time.
        """
        serialized = dict(self.serialized)
        # `self.serialized` holds the previous successful call, which may have recorded it.
        serialized.pop("greedy_fill_attempts", None)
        if split_function == "create_train_validation_test_splits":
            serialized["greedy_fill_attempts"] = labels.GREEDY_FILL_ATTEMPTS
        serialized["split_function_called"] = split_function
        serialized["split_parameters"] = copy.deepcopy(split_parameters)
        return serialized, json.dumps(serialized, indent=4, default=_json_param_default)

    def _save_serialized(
        self, serialized: dict, serialized_text: str, path_serialized: str | os.PathLike
    ) -> None:
        """Record a successful split call and write its JSON (unless `from_json` is regenerating it)."""
        self.serialized = serialized
        if self._write_split_json:
            with open(path_serialized, "w") as f:
                f.write(serialized_text)


if __name__ == "__main__":
    pass
