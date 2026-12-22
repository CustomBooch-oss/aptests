# Long-run covariances from the CRAN package sandwich (GPL), used only as an outside check of
# lags="andrews" and "auto", on columns divided by their root mean square: no sandwich code is
# copied into aptests. Run from the repo root:
#   Rscript scripts/sandwich_reference.R [library path]
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
library(sandwich)
lines <- c()
for (cs in c("small_null", "mid_null", "mid_alpha", "fat_tails", "wide")) {
  x <- as.matrix(read.csv(sprintf("tests/data/%s_r2.csv", cs), header = FALSE))
  ar1 <- apply(x, 2, function(v) as.numeric(stats::filter(v, 0.6, method = "recursive")))
  for (case in list(list("raw", x), list("ar1", ar1), list("one", ar1[, 1, drop = FALSE]))) {
    h <- scale(case[[2]], scale = FALSE)
    size <- sqrt(colMeans(h^2))
    for (type in c("Andrews", "Newey-West")) {
      v <- if (type == "Andrews") lrvar(sweep(h, 2, size, "/"), type = type, adjust = FALSE)
           else lrvar(sweep(h, 2, size, "/"), type = type, prewhite = FALSE, adjust = FALSE)
      s <- v * nrow(x) * outer(size, size)
      lines <- c(lines, sprintf('  "%s/%s/%s": [%s]', cs, case[[1]], type, paste(sprintf("%.17g", s), collapse = ", ")))
    }
  }
}
lines <- c(sprintf('  "_provenance": {"generated": "%s", "sandwich": "%s", "R": "%s"}',
                   Sys.Date(), packageVersion("sandwich"), getRversion()), lines)
writeLines(c("{", paste(lines, collapse = ",\n"), "}"), "tests/data/sandwich_reference.json")
