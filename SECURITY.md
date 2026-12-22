# Security policy

Please report a security problem privately, not in a public issue: open the repository's
[Security tab](https://github.com/CustomBooch-oss/aptests/security/advisories/new) and choose "Report a
vulnerability". You will get a first answer within 14 days. A confirmed problem is fixed in a new release, and the
changelog names it.

Fixes go into the latest release only.

aptests reads data files and computes statistics. It opens no network connection and runs no code from the files it
reads; only the example and validation scripts in the repository download data. Releases are built and uploaded to PyPI
by GitHub Actions through trusted publishing, without a stored password or token.
