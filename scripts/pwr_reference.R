# Power of the GRS test from pwr.f2.test in the R package pwr (GPL), used only as an outside check of
# grs_power: no pwr code is copied into aptests. pwr takes the noncentrality as f2 * (u + v + 1).
# Run from the repo root:
#   Rscript scripts/pwr_reference.R [library path]
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
g <- expand.grid(t = c(60, 120, 600), n = c(1, 5, 25), k = c(1, 5), total = c(0.1, 0.3, 1), own = c(0, 0.2, 0.5))
g <- g[g$total > g$own, ]
g$power <- mapply(function(t, n, k, total, own) {
  v <- t - n - k
  pwr::pwr.f2.test(u = n, v = v, f2 = t * (total^2 - own^2) / (1 + own^2) / (n + v + 1), sig.level = 0.05)$power
}, g$t, g$n, g$k, g$total, g$own)
rows <- sprintf("    [%d, %d, %d, %g, %g, %.17g]", g$t, g$n, g$k, g$total, g$own, g$power)
writeLines(c("{", sprintf('  "_provenance": {"generated": "%s", "pwr": "%s", "R": "%s"},',
                          Sys.Date(), packageVersion("pwr"), getRversion()),
             '  "columns": ["nobs", "n_assets", "n_factors", "sharpe_ratio", "factor_sharpe_ratio", "power"],',
             '  "cases": [', paste(rows, collapse = ",\n"), "  ]", "}"), "tests/data/pwr_reference.json")
