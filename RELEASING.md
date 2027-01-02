# Releasing

1. On `main`, set the version in `pyproject.toml` and `CITATION.cff` (with `date-released`), and give the changes and
   the date a section in `CHANGELOG.md`. Wait for CI to pass on that commit. Run the `weekly` workflow on it too, and
   compare what each simulation prints with the figures in the docs: the seeds are fixed, so a figure that differs is
   out of date.
2. Draft a GitHub release with the tag `v<version>` and the changelog section as its notes, and publish it. Publishing
   creates the tag, and Zenodo gives the release a DOI.
3. The release starts `.github/workflows/publish.yml`. Its build job checks that the tag equals the version and
   builds the wheel and the source archive with the tools in `.github/requirements/build.txt`. Its test job runs the
   tests on that wheel. Its publish job then waits for a reviewer's approval in the `pypi` environment.
   If its run fails for a reason outside the package, fix the workflow on `main` and start it by hand with the tag:
   `gh workflow run publish.yml -f tag=v<version>`. It builds the same tag.
4. Approve it. The upload uses PyPI's trusted publishing, so no token is stored, and adds attestations that link the
   files to this repository and workflow.
5. Install the new version from PyPI in a clean environment and run the example in the README. The conda-forge recipe
   follows from the new source archive and its SHA-256.

The tools that build the package and the documentation site have fixed versions and hashes in `.github/requirements`.
The first lines of each file give the [uv](https://docs.astral.sh/uv/) command that writes it again, to be run with
`--upgrade` for newer versions. Run the one for the site after a change of the `docs` group in `pyproject.toml`.

A version on PyPI cannot be replaced. If a release is broken, fix it in a new version and yank the old one on PyPI.
