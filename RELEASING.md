# Releasing

1. On `main`, set the version in `pyproject.toml` and `CITATION.cff` (with `date-released`), and give the changes and
   the date a section in `CHANGELOG.md`. Wait for CI to pass on that commit. Run the `weekly` workflow on it too, and
   compare what each simulation prints with the figures in the docs: the seeds are fixed, so a figure that differs is
   out of date.
2. Draft a GitHub release with the tag `v<version>` and the changelog section as its notes, and publish it. Publishing
   creates the tag, and Zenodo gives the release a DOI.
3. The release starts `.github/workflows/publish.yml`. Its build job checks that the tag equals the version, runs the
   tests and builds the wheel and the source archive. Its publish job then waits for a reviewer's approval in the
   `pypi` environment.
4. Approve it. The upload uses PyPI's trusted publishing, so no token is stored, and adds attestations that link the
   files to this repository and workflow.
5. Install the new version from PyPI in a clean environment and run the example in the README. The conda-forge recipe
   follows from the new source archive and its SHA-256.

A version on PyPI cannot be replaced. If a release is broken, fix it in a new version and yank the old one on PyPI.
