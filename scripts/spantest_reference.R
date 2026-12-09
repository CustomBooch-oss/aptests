# Reference values from the CRAN package spantest (GPL-3), used only as an outside check:
# no spantest code is copied into aptests. Run from the repo root:
#   Rscript scripts/spantest_reference.R [library path]
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
library(spantest)
cases <- c("small_null", "mid_null", "mid_alpha", "fat_tails", "wide")
tests <- c("span_grs", "span_f1", "span_f2", "span_hk", "span_km", "span_py")
lines <- c()
for (cs in cases) {
  r1 <- as.matrix(read.csv(sprintf("tests/data/%s_r1.csv", cs), header = FALSE))
  r2 <- as.matrix(read.csv(sprintf("tests/data/%s_r2.csv", cs), header = FALSE))
  for (tn in tests) {
    out <- tryCatch(get(tn)(r1, r2), error = function(e) NULL)
    if (is.null(out)) next
    lines <- c(lines, sprintf('  "%s/%s": {"stat": %.17g, "pval": %.17g}', cs, tn, out$stat, out$pval))
  }
}
lines <- c(sprintf('  "_provenance": {"generated": "%s", "spantest": "%s", "R": "%s"}',
                   Sys.Date(), packageVersion("spantest"), getRversion()), lines)
writeLines(c("{", paste(lines, collapse = ",\n"), "}"), "tests/data/spantest_reference.json")
cat(sprintf("spantest %s: %d values\n", packageVersion("spantest"), length(lines)))
