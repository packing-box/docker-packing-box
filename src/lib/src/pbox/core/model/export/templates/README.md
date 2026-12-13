# $title

$description.

This tool was exported from the [Packing Box](https://github.com/packing-box/docker-packing-box) on $date. It embeds the
 computation of the features its model uses and the model itself, in pure Python (standard library only): it runs
 anywhere Python 3.10+ runs, and can be compiled into a single native executable.

## Usage

```console
$$ $tool path/to/executable [more executables or folders...]
path/to/executable: $example_label
```

Options: `--json` (one JSON object per executable), `--features` (with `--json`, include the feature values),
 `--recursive` (look into subfolders). The exit code is 1 if an executable could not be processed.

It can also be used as a library:

```python
>>> import $package
>>> $package.predict("path/to/executable")
{'format': 'PE32', 'class': ..., 'label': ..., 'probability': ...}
```

## Installation and build

- From source: `pip install .`, or `python -m $package ...` from the `src` folder.
- Single file for any platform with Python 3.10+: `make pyz` gives `dist/$tool.pyz`, run with `python $tool.pyz ...`.
- Native executable: `make native` (with [Nuitka](https://nuitka.net)) gives `dist/$tool` for the current platform.
  Python cannot be cross-compiled: the GitHub Actions workflow (`.github/workflows/build.yml`) builds one executable
  per platform (Linux x86-64 and ARM64, Windows, macOS) and the `.pyz` file, after running the tests.

## Model

| | |
| --- | --- |
| Source model | `$model` |
| Algorithm | $algorithm |
| Parameters | $parameters |
| Preprocessing | $preprocessors |
| Classes | $classes |
| Formats | $formats |
| Training dataset | `$dataset` ($executables executables ; labels: $counts) |

$performance
## Features

The $n_features features below are computed for each executable, in this order (missing values are set to -1):

$features_table

$sources

## Validation

$validation

## License

GNU General Public License v3.0 or later (see `LICENSE`), as the Packing Box from which this code comes.
