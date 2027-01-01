# Contributing to aptests

Bug reports, questions, corrections to the docs and new methods are all welcome. You do not need to write code to help: a result that looks wrong, or a page that confused you, is worth an [issue](https://github.com/CustomBooch-oss/aptests/issues).

**Please open an issue before a pull request**, for small fixes too. Then either:

- **ask in the issue to be assigned**, if you want to make the change yourself, and start once you are; or
- **leave it there**, and we will take care of it.

This way two people do not fix the same thing, and we agree on a change before you spend time on it. A pull request without an assigned issue may be closed.

If an AI model found the problem, please name the model at the end of "What happened, and what you expected" in the bug report, for example "Found by Kimi K3.1 Pro." You do not need to say how you used it. Run the example yourself before you post it.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## Set up

You need Python 3.11 or later and pip 25.1 or later. Once the issue is assigned to you, [fork the repository](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo), then, in a virtual environment:

```bash
git clone https://github.com/YOUR-NAME/aptests
cd aptests
git checkout -b my-change
pip install -e ".[test]" --group lint --group docs
```

With uv, `uv sync` sets up the same environment. `pre-commit install` formats and lints before each commit, if you like.

## Check your change

These are the main checks that run on every pull request:

```bash
ruff format .            # format
ruff check .             # lint
mypy src                 # types
pytest -n auto           # tests
mkdocs build --strict    # docs
```

While you work, run only the tests of your module, for example `pytest tests/test_two_pass.py`.

| If you changed | Also do this |
| :--- | :--- |
| behaviour, or fixed a bug | add a test that fails without the change |
| a number that users see | say so in one line of [CHANGELOG.md](CHANGELOG.md), with what they should do; the details go in [docs/changelog.md](docs/changelog.md) at the release |
| a page in `docs/how-to/` | run `python scripts/notebooks.py`, which rewrites the notebooks |
| a function that takes seconds | run `python scripts/benchmark.py`, which checks its answer, speed and memory |
| a function that runs often | see how fast it is with `pytest benchmarks --codspeed` (after `pip install -e . --group bench`) |

### Benchmarks on CodSpeed

Every pull request is benchmarked on [CodSpeed](https://app.codspeed.io/CustomBooch-oss/aptests), which comments if a function got slower. Two sets of benchmarks run, in `benchmarks/`:

- `test_monthly.py`: the calls most analyses make, on 50 years of monthly returns, measured by CPU simulation, which counts instructions and gives the same number on every run;
- `test_problems.py`: the slow problems of `scripts/benchmark.py`, timed on a dedicated machine.

Add a benchmark to `test_monthly.py` for a new function that analyses call often, and a problem to `scripts/benchmark.py` for one that takes seconds.

## Add a method

Every new method needs a check against something outside aptests before it is merged: another package, a published example, an exact identity, or a simulation of how often it rejects a true null.

1. Follow the [conventions](docs/conventions.md) for names, arguments, results and errors. `tests/test_api.py` enforces most of them.
2. Write a second version from the paper in `tests/independent.py`, to compare with yours.
3. Add the tests to the file of its module in `tests/`.
4. Add the paper to `docs/references.md`, and a grade for the evidence to the table in `docs/validation.md`.

## Open a pull request

Push your branch to your fork and open the pull request against `main`. Say what changes and why, and link the issue assigned to you. If a check fails and you cannot see why, ask in the pull request.

Maintainers: [RELEASING.md](RELEASING.md) describes how a version is published.
