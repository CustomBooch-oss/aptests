# From the command line

With pandas installed, `aptests report` runs `evaluate` on two CSV files whose first column is the date and whose other columns are returns. Kenneth French's files work as downloaded. They are in percent, the portfolio files hold total returns, and the factor file holds the risk-free rate:

```bash
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns --factor-columns Mkt-RF,SMB,HML -o ff3.html
```

`aptests check portfolios.csv factors.csv --percent --risk-free RF --total-returns` reads the same files and prints what `check_data` finds, without running the report. Its exit code is 1 when there are issues.

`--lags` takes an integer, `auto`, `andrews` or `llsw`, `--dropna` drops dates with missing values, `--bootstrap 999 --seed 1` adds bootstrap results (premia, rank test, HJ test) that are the same on every run (with an integer or `auto` for `--lags`), and `aptests report --help` lists every option. `python -m aptests` is the same command.

## What it accepts, and what it refuses

`read_returns` reads files by the same rules, but leaves a date that appears twice to `align` and `check_data`.

- **The first table in the file.** Notes above it and further tables below it are skipped, so for French's files the command reads the first table: monthly, value-weighted returns. Blank lines are ignored.
- **Nothing in between.** A comment inside the table, or a dated row with too few or too many fields, is refused.
- **Separators.** Commas, tabs, or semicolons with decimal commas (European spreadsheet exports).
- **Dates.** `199001`, `19900131`, `1990`, `1990-01-31`, `Jan 1990` and most other ways of writing a date, with four-digit years, in any order. Annual files are matched by year (`1990` matches `1990-12-31`) and monthly files by month, so a month-end date matches `199001`; other files are matched by day. Dates such as `01.02.1990`, which read differently day-first and month-first, are refused: write them as `1990-02-01`. Only dates in both files are used, and the command prints how many and which. A date that appears twice is an error.
- **Missing values.** Blank cells, `NA`, and French's codes `-99.99` and `-999` are missing. Then the command stops unless `--dropna` is given.
- **Units.** If the returns look like percent without `--percent` (a typical absolute return above 0.4 per period, or above 0.2 with a loss of more than 150%), `report` refuses them; it warns above 0.2 otherwise, as annual returns can be that large, and `check` only warns; if they look like decimals with it, both warn.
- **Text columns** are refused, with the column's name.
