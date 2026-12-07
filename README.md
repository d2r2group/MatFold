<div align="center">
  <img alt="MatFold Logo" src=logo.svg width="200"><br>
</div>

# `MatFold` – Cross-validation Protocols for Materials Science Data 

[![CI](https://github.com/d2r2group/MatFold/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/d2r2group/MatFold/actions/workflows/ci.yml)
![Python - Version](https://img.shields.io/pypi/pyversions/MatFold)
[![PyPI - Version](https://img.shields.io/pypi/v/MatFold?color=blue)](https://pypi.org/project/MatFold)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.13147391.svg)](https://doi.org/10.5281/zenodo.13147391)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This is a Python package for gaining systematic insights into materials discovery models’ 
performance through standardized, reproducible, and featurization-agnostic chemical and structural cross-validation protocols.

Changes between versions are listed in the [CHANGELOG](CHANGELOG.md).

Please, cite the following [paper](https://doi.org/10.1039/D4DD00250D) if you use the framework in your research:
```
@article{Witman2025Mar,
	author = {Witman, Matthew D. and Schindler, Peter},
	title = {{MatFold: systematic insights into materials discovery models' performance through standardized cross-validation protocols}},
	journal = {Digital Discovery},
	volume = {4},
	number = {3},
	pages = {625--635},
	year = {2025},
	month = mar,
	issn = {2635-098X},
	publisher = {RSC},
	doi = {10.1039/D4DD00250D}
}
```

## Use of AI in Development

Up to v1.3.3, the code was written fully by hand. For v2, AI (Claude Opus 5.5) was used to find and fix bugs and to refactor the code.

## Installation

`MatFold` can be installed using `pip` (or `uv`) by running `pip install MatFold` (or `uv pip install MatFold`).

Alternatively, this repository can be downloaded/cloned and then installed by running `pip install .` inside the main folder.

## Usage

### ![Colab Banner](https://img.shields.io/badge/Colab-F9AB00?style=for-the-badge&logo=googlecolab&color=525252) Tutorial on Google Colab

An example of how `MatFold` can be used to study out-of-distribution generalization is demonstrated on a `MatMiner` dataset: [Link to Google Colab Notebook](https://colab.research.google.com/drive/1OGGyq7AFgb57zEPbMpGsm5AGGmFbpmbX).

### Data Preparation and Loading

To utilize `MatFold`, the user has to provide their materials data as a Pandas dataframe and 
a dictionary for initialization: 
`df` and `bulk_dict`.

The dataframe `df` has to contain as a first column the strings of either form `<structureid>` or
`<structureid>:<structuretag>` (where `<structureid>` refers to a bulk ID and `<structuretag>` 
refers to an identifier of a derivative structure). All other columns are optional and are 
retained during the splitting process by default; none may be named like the split label columns that
`MatFold` adds (`structureid`, `composition`, `chemsys`, `sgnum`, `pointgroup`, `crystalsys`, `elements`,
`nelements`, `periodictablerows`, `periodictablegroups`). Columns may hold objects such as pymatgen `Structure`s,
ASE `Atoms` or numpy arrays: the DataFrames returned by `create_train_validation_test_splits` and
`create_loo_split` hold the original objects, while the written CSV files hold their string form
(`create_nested_splits` only writes CSV files).

The dictionary `bulk_dict` has to contain `<structureid>` as keys and the corresponding bulk structures
as values: pymatgen `Structure`s, ASE `Atoms` (converted to `Structure`s; `MatFold` does not import `ase`)
or `Structure.as_dict()` dictionaries. This dictionary can also be directly created from cif files 
using the convenience function `cifs_to_dict`. The user should ensure that all bulk structures that 
are referred to in the `df` labels are provided in `bulk_dict` (and each string 
specifying `structureid` should match).

During initialization of `MatFold` the user can also pick a random subset of the data by specifying the 
variable `return_frac`, the fraction of the unique bulk structures (`structureid`s, not rows) to keep; all rows
of a kept structure are kept. When this value is set to less than 1.0, then the variable 
`always_include_n_elements` can be specified to ensure that materials with a certain number of unique elements 
is always included (*i.e.*, not affected by the `return_frac` sampling). 
For example, `always_include_n_elements=[1, 2]` would ensure that all elemental and binary compounds remain 
in the selected subset of the data.

### Creating Splits with Different Chemical and Structural Holdout Strategies

Once the `MatFold` class is initialized with the material data, the user can choose from various chemical and 
structural holdout strategies when creating their splits. The available splitting options are: 
- `index` (or `random`) [naive random splitting]
- `structureid` (or `structure`) [split by parent bulk structure - this is identical to `index` for datasets where each entry corresponds to a unique bulk structure]
- `composition` (or `comp`)
- `chemsys` (or `chemicalsystem`)
- `sgnum` (or `spacegroup`, `spacegroupnumber`): the space group *symbol* (*e.g.*, `Fm-3m`), despite the name
- `pointgroup` (or `pg`, `pointgroupsymbol`, `pgsymbol`, `pointgroupnumber`): the point group symbol (*e.g.*, `m-3m`)
- `crystalsys` (or `crystalsystem`)
- `elements` (or `elems`)
- `periodictablerows` (or `ptrows`)
- `periodictablegroups` (or `ptgroups`)

The symmetry labels (`sgnum`, `pointgroup`, `crystalsys`) come from pymatgen's `SpacegroupAnalyzer` with a
symmetry tolerance `symprec` of 0.1 Å (the constant `MatFold.data.SYMPREC`; to change it, set
`MatFold.data.SYMPREC = ...` before constructing a `MatFold`). The split JSON records the value used
(see [Reproducibility](#reproducibility)).

Further, the user can analyze the distribution of unique split values and the corresponding 
fraction (prevalence) in the dataset by using the class function `split_statistics`. 
There are several optional variables that the user can specify (full list in the documentation below). 
Most, notably the number of inner and outer splits for nested folding are specified in 
`n_inner_splits` and `n_outer_splits`, respectively. If either of these two value is set to 0, 
then `MatFold` will set them equal to the number of possible split label option (*i.e.*, this corresponds 
to leave-one-out cross-validation); for `n_inner_splits`, this number is taken anew for each outer fold.

The user can also create a single leave-one-out split (rather than all possible splits) by utilizing the class 
function `create_loo_split` while specifying a single label that is to be held out in `loo_label` for 
the specified `split_type`. It returns the train and test DataFrames.

### Train/Validation/Test Splits

The class function `create_train_validation_test_splits` creates a single train/validation/test split, holding out
labels of `split_type_test` for the test set and then labels of `split_type_validation` for the validation set.
For each set, the labels are chosen by a seeded greedy random fill: the labels are shuffled and walked once, and a
label is held out if the held-out fraction does not exceed `test_fraction + fraction_tolerance` and either fewer than
`n_test_min` labels are held out yet or the label brings the fraction closer to the target. Any label may be held
out, including frequent ones (*e.g.*, a common element) as long as they fit under the target.
Every material holding a held-out label goes to that set, so no train or validation material holds a test label
(except those kept by `keep_n_elements_in_train`, see below).

- The resulting fractions are centered on the requested ones. When `n_test_min` (or `n_validation_min`) binds for
  element-type splits (`elements`, `periodictablerows`, `periodictablegroups`), they tend to lie above the target,
  because every held-out element sends all materials containing it to that set.
- If no fill meets the target fraction and minimum label count after a fixed number of reshuffles
  (`MatFold.labels.GREEDY_FILL_ATTEMPTS`), split types with one label per material (all but the element-type ones)
  try a fill that starts from the `n_test_min` smallest labels; if even those exceed the target, no split exists
  and a `ValueError` is raised at once. Otherwise a combination search runs. It skips label sets that already
  exceed the target, checks a limited number of sets (`MatFold.labels.SEARCH_CHECK_BUDGET`) and otherwise raises a
  `ValueError`; lower `n_test_min` (or `n_validation_min`) or raise `fraction_tolerance` in that case. Both
  constants may be set (*e.g.*, `MatFold.labels.SEARCH_CHECK_BUDGET = 1_000_000`) and are read at split time.
  `GREEDY_FILL_ATTEMPTS` changes the split, so the split JSON records it; `SEARCH_CHECK_BUDGET` only decides
  whether a split raises and is not recorded.
- `fraction_tolerance` bounds the test fraction (of the whole data set) and the validation fraction of the
  train+validation data, both bounds included. The train fraction is not checked on its own, so it can miss
  `train_fraction` by more than the tolerance.
- `keep_n_elements_in_train` takes precedence over held-out labels: the materials it keeps in train may contain a
  test or validation label (for example, `keep_n_elements_in_train=2` keeps every binary in train, including
  binaries with a held-out element). The same applies in `create_nested_splits` and `create_loo_split`.
  This covers the labels the fill chooses, not `default_validation` and `default_test`: a kept material holding
  one of those raises a `ValueError`.
- `default_*` labels that no material holds (*e.g.*, `default_test=[225]` for `sgnum`, whose labels are symbols
  such as `Fm-3m`) have no effect; a `UserWarning` names them.

Besides the CSV files, the function writes a `.summary.json` file. Its fields `split_method_trainval_test` and
`split_method_train_val` record how the labels were chosen (`"greedy"`, `"smallest_first"` or `"search"`),
`n_keep_n_elements_in_train_with_test_label` counts the train/validation materials kept by
`keep_n_elements_in_train` that contain a test label, and `n_keep_n_elements_in_train_with_validation_label`
the train materials it keeps that contain a validation label.

### Reproducibility

Every split function writes a JSON file from which the class function `from_json` regenerates the same split.
The JSON is written last, only if the split succeeds, so a call that raises leaves no JSON behind (nor replaces
the JSON of an earlier split of the same name). `from_json` writes the split CSVs and summary but never the JSON,
so the file it reads stays unchanged.
A split depends only on `seed`, the data and the parameters of that call, not on splits made earlier on the
same `MatFold` instance. `MatFold` neither seeds nor uses the global `random` and `np.random` streams.

The JSON also records the `MatFold` version that wrote it and, under `library_versions`, the installed `pymatgen`,
`pymatgen-core` (which holds pymatgen's code), `spglib` and `numpy` versions, since the symmetry labels (`sgnum`,
`pointgroup`, `crystalsys`) can change between pymatgen/spglib versions, and numpy does not promise the same random
stream across versions. It also records the constants that change splits:
`symprec` (`MatFold.data.SYMPREC`, the value used when the `MatFold` was constructed) and, for train/validation/test
splits, `greedy_fill_attempts` (`MatFold.labels.GREEDY_FILL_ATTEMPTS`, the value at split time).
`from_json` issues a `UserWarning` when

- a version in the JSON's `library_versions` differs from the installed one;
- the JSON's `symprec` differs from `MatFold.data.SYMPREC`, or its `greedy_fill_attempts` from
  `MatFold.labels.GREEDY_FILL_ATTEMPTS` (set them to the JSON's values to reproduce its splits);
- the JSON was written before `MatFold` v2.0.0 (its splits may differ; install the version that wrote it to
  regenerate them);
- the JSON holds no data checksums while `enforce_checksums=True` (then `df` and `bulk_dict` cannot be checked).

The `df` checksum is exact: if `df` is read from a CSV file, read it with
`pd.read_csv(..., float_precision="round_trip")`, so that floats come back unchanged. The `bulk_dict` checksum
of a JSON written before v2.0.0 uses another formula, so it never matches under `enforce_checksums=True`.

### Example Use

Below find an example of how running `MatFold` could look like:

```python
from MatFold import MatFold
import pandas as pd
import json

# Ensure that first column contains the correct label format
df = pd.read_csv("data.csv")
with open("bulk.json", "r") as fp:
    # Ensure all bulk pymatgen dictionaries are contained with the same key as specified in `df`
    bulk_dict = json.load(fp)

# Initialize MatFold and work with 50% of the dataset, but ensure to include all binary compounds
mf = MatFold(df, bulk_dict, return_frac=0.5, always_include_n_elements=[2])
stats = mf.split_statistics("crystalsys")
print(stats)  # print out statistics for the `crystalsys` split strategy
# Create all nested (and non-nested) splits utilizing `crystalsys` with the outer
# split being leave-one-out and the inner splits being split into 5.
mf.create_nested_splits(
    "crystalsys",
    n_outer_splits=0,
    n_inner_splits=5,
    output_dir="./output/",
    verbose=True,
)
# Create a single leave-one-out split where Iron is held out from the dataset
train_df, test_df = mf.create_loo_split(
    "elements", "Fe", output_dir="./output/", verbose=True
)
# Create a train/validation/test split holding out elements for the test set and
# space groups for the validation set
train_df, val_df, test_df = mf.create_train_validation_test_splits(
    "sgnum",
    "elements",
    train_fraction=0.7,
    validation_fraction=0.1,
    test_fraction=0.2,
    output_dir="./output/",
)
# Regenerate the train/validation/test split from its JSON file
mf2 = MatFold.from_json(
    df, bulk_dict, "./output/mf.sgnum-val_elements-test_0.7-0.1-0.2.json"
)
```

## Code Documentation

Below find a detailed documentation of all `MatFold` capabilities and description of variables.

### Function `cifs_to_dict`

```python
def cifs_to_dict(directory: str | os.PathLike) -> dict[str, dict[str, Any]]
```

Converts a directory of cif files into a dictionary with keys '\<filename>' (of `<filename>.cif`) 
and values 'pymatgen dictionary' (parsed from `<filename>.cif`). The extension is matched
case-insensitively, and only the final one is removed (`a.cif.cif` gives the key `a.cif`). Two files that differ
only in the case of their extension (`a.cif`, `a.CIF`) raise a `ValueError`.

**Arguments**:

- `directory`: Directory where cif files are stored

**Returns**:

Dictionary of cif files with keys '\<filename>' (of `<filename>.cif`), in file name order.
Can be used as input `bulk_dict` to `MatFold` class.

### Class `MatFold`

A class for handling materials data and creating cross-validation splits.

This class provides functionality for processing materials data and creating
various types of cross-validation splits based on the following criteria 
(strings may also contain underscores at any point, e.g. `chemical_system`):
- `index` (or `random`)
- `structureid` (or `structure`)
- `composition` (or `comp`)
- `chemsys` (or `chemicalsystem`)
- `sgnum` (or `spacegroup`, `spacegroupnumber`): the space group *symbol* (*e.g.*, `Fm-3m`), despite the name
- `pointgroup` (or `pg`, `pointgroupsymbol`, `pgsymbol`, `pointgroupnumber`): the point group symbol (*e.g.*, `m-3m`)
- `crystalsys` (or `crystalsystem`)
- `elements` (or `elems`)
- `periodictablerows` (or `ptrows`)
- `periodictablegroups` (or `ptgroups`)

### \_\_init\_\_

```python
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
```

MatFold class constructor

**Arguments**:

- `df`: Pandas dataframe with the first column containing strings of either form `<structureid>` or
`<structureid>:<structuretag>` (where \<structureid> refers to a bulk ID and \<structuretag> refers to
an identifier of a derivative structure). It must not be empty, its index must be unique, and no column may be
named like a split label column (see above). All other columns
are optional and may be retained specifying the `cols_to_keep` parameter described below.
- `bulk_dict`: Dictionary containing \<structureid> as keys (strings) and the corresponding bulk structure as
values: a pymatgen `Structure`, an ASE `Atoms` (converted to a `Structure`; `ase` itself is not imported;
its cell must have a nonzero volume) or a `Structure.as_dict()` dictionary.
- `return_frac`: The fraction of the unique bulk structures (`structureid`s, not rows) of `df` that is
utilized during splitting, drawn at random with `seed`; all rows of a kept structure are kept.
Must be larger than 0.0 and equal/less than 1.0 (=100%), and select at least one structure.
- `always_include_n_elements`: A list of number of elements for which the corresponding materials are
always to be included in the dataset (for cases where `return_frac` < 1.0).
- `cols_to_keep`: List of columns to keep in the splits. If left `None`, then all columns of the
original df are kept.
- `keep_splitlabel_cols`: Whether to keep the split label columns in the splits.
- `write_data_checksums`: Whether to write the checksums of the data in `df` and `bulk_dict` to json.
Object cells in `df` are supported if they are pymatgen-like (`as_dict()`), ASE-like `Atoms` or numeric
numpy arrays (hashed exactly; about 1 ms per 40-site pymatgen `Structure`); any other unhashable cell raises a
`ValueError` (set `write_data_checksums=False` to skip the checksums). The `bulk_dict` checksum covers only its keys.
- `seed`: Seed for selecting random subset of data and splits. Every random draw (the `return_frac`
subsample and each split) uses its own generator seeded with `seed`; the global `random` and `np.random`
streams are neither seeded nor used.


#### from\_json

```python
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
```

Reconstruct a `MatFold` class instance, along with its associated splits, from a JSON file
previously generated by the `create_nested_splits`, `create_train_validation_test_splits`, 
or `create_loo_split` methods. The same `df` and `bulk_dict` used during the original 
split creation must be provided to guarantee that the exact splits are regenerated.
Each JSON reproduces its own split, regardless of the splits made before it on the same instance.
A `UserWarning` is issued on a pymatgen/pymatgen-core/spglib/numpy version mismatch, a `symprec` or `greedy_fill_attempts`
mismatch, for a JSON written before v2.0.0,
and for a JSON without data checksums when `enforce_checksums=True` (see [Reproducibility](#reproducibility)).

**Arguments**:

- `df`: Pandas dataframe with the first column containing strings of either form `<structureid>` or
`<structureid>:<structuretag>` (where \<structureid> refers to a bulk ID and \<structuretag> refers to
an identifier of a derivative structure). All other columns are optional and may be retained specifying the
`cols_to_keep` parameter described below.
- `bulk_dict`: Dictionary containing \<structureid> as keys and the corresponding bulk structure as
values (a pymatgen `Structure`, an ASE `Atoms` or a `Structure.as_dict()` dictionary; it need not be the
form used to write the JSON, since only the keys are checksummed).
- `json_file`: Location of JSON file that is created when MatFold is used to generate splits.
- `create_splits`: Whether to create splits with the same json settings. The split CSVs and summary are
written; the split JSON is not, so `json_file` is never overwritten.
- `enforce_checksums`: If `True`, checksums of the provided `df` and `bulk_dict` are compared to the 
checksums stored in the json_file. If they do not match, an error is raised (a JSON written before v2.0.0
always fails the `bulk_dict` check). If the json_file holds no checksums, a warning is issued instead. If `False`, nothing is checked and no checksum warning is issued.
- `write_base_str`: Base string for writing split files. If not `None`, overwrites the value stored 
in the json_file.
- `output_dir`: Directory where split files are written to. If not `None`, overwrites the value stored 
in the json_file.
- `verbose`: If `True`, prints additional information during split creation. If not `None`, overwrites the 
value stored in the json_file.

**Returns**:

MatFold class instance


### split\_statistics

```python
def split_statistics(split_type: str) -> dict[Any, float]
```

Analyze statistics for splits of `split_type`.

**Arguments**:

- `split_type`: String specifying the splitting type

**Returns**:

Dictionary with keys of unique split labels (of the label's own type, *e.g.* `int` for `index`), sorted, and
the fraction of materials holding each label in the entire dataset.

### create\_train\_validation\_test\_splits

```python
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
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]
```
Create train, validation, and test splits based on two specified split types.

The test labels are chosen first, then the validation labels from the rest, each by a seeded greedy random fill
with a budgeted combination search as fallback (see [Train/Validation/Test Splits](#trainvalidationtest-splits)).
The splits are saved in `output_dir` as `<write_base_str>.<split_type_validation>-val_<split_type_test>-test_<train>-<validation>-<test>.<train/validation/test>.csv`,
together with a `.summary.json` and a `.json` file (for `from_json`) of the same base name.

**Arguments**:
- `split_type_validation`: String specifying the splitting type for the validation set.
- `split_type_test`: String specifying the splitting type for the test set.
- `train_fraction`: Fraction of the dataset to be used for training. If omitted, the rest after the validation
and test fractions.
- `validation_fraction`: Fraction of the dataset to be used for validation. If omitted, the rest after the
train and test fractions (0.0 if `train_fraction` is omitted too).
- `test_fraction`: Fraction of the dataset to be used for testing.
- `fraction_tolerance`: Allowed absolute deviation of the test fraction from `test_fraction`, and of the
validation fraction of the train+validation data from `validation_fraction / (train_fraction + validation_fraction)`.
The train fraction is not checked on its own.
- `keep_n_elements_in_train`: List of number of elements for which the corresponding materials are kept
in the train set by default. For example, '2' will keep all binaries in the training set, even those
holding a test or validation label.
- `default_train`: List of split labels which are put in the train set by default.
- `default_validation`: List of split labels which are put in the validation set by default.
- `default_test`: List of split labels which are put in the test set by default. Each `default_*` parameter also
accepts a single label instead of a list. A `ValueError` is raised if a
label is in more than one of `default_train`, `default_validation` and `default_test`, or if a material kept in
train by `keep_n_elements_in_train` holds a `default_validation` or `default_test` label. A `UserWarning` is
issued for `default_*` labels that no material holds.
- `n_validation_min`: Minimum number of labels in the validation set.
- `n_test_min`: Minimum number of labels in the test set.
- `write_base_str`: Beginning string of generated file names of the written splits.
- `output_dir`: Directory where the files are written to.
- `verbose`: Whether to print detailed information during execution.

**Returns**:

Tuple containing train, validation, and test DataFrames (with the `cols_to_keep` columns), holding the
original objects of `df` (the CSV files hold their string form).
Validation DataFrame may be None if `validation_fraction` is 0.

### create\_nested\_splits

```python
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
```

Create splits based on `split_type`, `n_inner_splits`, `n_outer_splits` among other specifications.

The splits are saved in `output_dir` as csv files named `<write_base_str>.<split_type>.k<i>_outer.<train/test>.csv` and
`<write_base_str>.<split_type>.k<i>_outer.l<j>_inner.<train/test>.csv` for all outer (index `<i>`) and inner
splits (index `<j>`), respectively. Additionally, a summary of the created splits is saved as
`<write_base_str>.<split_type>.summary.k<n_outer_splits>.l<n_inner_splits>.<self.return_frac>.csv`.
Lastly, a JSON file is saved that stores all relevant class and function variables to recreate the splits
utilizing the class function `from_json` and is named `<write_base_str>.<split_type>.json`.

**Arguments**:

- `split_type`: String specifying the splitting type.
- `n_inner_splits`: Number of inner splits (for nested k-fold); if set to 0, then `n_inner_splits` is set
equal to the number of inner test possibilities of each outer fold (i.e., each inner test set holds one
possibility out for all possible options; the summary file name then holds `l0`)
- `n_outer_splits`: Number of outer splits (k-fold); if set to 0, then `n_outer_splits` is set equal to the
number of test possibilities (i.e., each outer test set holds one possibility out for all possible options)
- `fraction_upper_limit`: If a split possibility is represented in the dataset with a fraction above
this limit then the corresponding indices will be forced to be in the training set by default.
- `fraction_lower_limit`: If a split possibility is represented in the dataset with a fraction below
this limit then the corresponding indices will be forced to be in the training set by default.
It must not be larger than `fraction_upper_limit`.
- `keep_n_elements_in_train`: List of number of elements for which the corresponding materials are kept
in the train set by default (i.e., not k-folded). For example, '2' will keep all binaries in the training set.
- `min_train_test_factor`: Minimum factor that the training set needs to be
larger (for factors greater than 1.0) than the test set.
- `inner_equals_outer_split_strategy`: If true, then the inner splitting strategy used is equal to
the outer splitting strategy, if false, then inner splitting strategy is random (by index).
- `write_base_str`: Beginning string of csv file names of the written splits
- `output_dir`: Directory where the splits are written to
- `verbose`: Whether to print out details during code execution.

**Returns**:

None. The splits are only written as CSV files, which hold the string form of any objects in `df`.

### create\_loo\_split

```python
def create_loo_split(
        self,
        split_type: str,
        loo_label: str,
        keep_n_elements_in_train: list[int] | int | None = None,
        write_base_str: str = "mf",
        output_dir: str | os.PathLike | None = None,
        verbose: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
```

Create leave-one-out split based on `split_type`, specified `loo_label` and `keep_n_elements_in_train`.

The splits are saved in `output_dir` as csv files named `<write_base_str>.<split_type>.loo.<loo_label>.<train/test>.csv`. 
Additionally, a summary of the created split is saved as `<write_base_str>.<split_type>.summary.loo.<loo_label>.<self.return_frac>.csv`.
Lastly, a JSON file is saved that stores all relevant class and function variables to recreate the splits
utilizing the class function `from_json` and is named `<write_base_str>.<split_type>.loo.<loo_label>.json`.
A "/" in `loo_label` (*e.g.* point group `2/m`) becomes "_" in all file names.

**Arguments**:

- `split_type`: String specifying the splitting type.
- `loo_label`: Label specifying which single option is to be left out (i.e., constitute the test set).
This label must be a valid option for the specified `split_type`.
- `keep_n_elements_in_train`: List of number of elements for which the corresponding materials are kept
in the train set by default (i.e., not k-folded). For example, '2' will keep all binaries in the training set.
- `write_base_str`: Beginning string of csv file names of the written splits
- `output_dir`: Directory where the splits are written to
- `verbose`: Whether to print out details during code execution.

**Returns**:

Tuple of the train and test DataFrames (with the `cols_to_keep` columns), holding the original
objects of `df` (the CSV files hold their string form).

