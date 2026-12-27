# Stability

From version 1.0, aptests follows [semantic versioning](https://semver.org/).

## What is the public API

Everything listed in the [API reference](api.md): the functions and result classes exported from `aptests`, their arguments, and the attributes and methods of the results. Names that start with an underscore, and modules imported directly (`aptests.two_pass`, ...), are not public.

## What a release may change

- **Patch (1.0.x):** bug fixes, and speed or memory improvements that leave the results the same up to the last digits. A fix may change a number when the old one was wrong; the changelog says which, and why.
- **Minor (1.x):** new functions, new keyword-only options with defaults that keep the old behaviour, new result attributes. A minor release may also change a default when the old one gave badly wrong rejection rates; the changelog says so.
- **Major (2.0):** removing or renaming anything public, changing a default, or changing what a function returns.

Before anything public is removed, it is deprecated for at least one minor release, with a `DeprecationWarning` that names the replacement. Version 2.0 makes a few smaller changes without a warning before them: `conf_int` takes `confidence_level` by keyword only, arrays in results cannot be written to, and more data that cannot be returns, or is out of time order, is refused (see [upgrading](upgrading.md)).

## What is not covered

- The text of `print`, `summary()`, `to_markdown()` and `__repr__` output, of `TestResult.name` and `TestResult.null`, and of error messages: read the numbers from the attributes, not from the printed text.
- Results in the last few digits. Statistics are checked against independent references, often to `1e-9` (see [How it is validated](validation.md)), but a new NumPy, SciPy or BLAS may move the last digits.
- Python and dependency floors: a minor release may drop a Python version that has reached its end of life, and raise the NumPy or SciPy floor to match.
