# Pesaran CD statistics from the CRAN package plm (GPL), used only as an outside check of pesaran_cd:
# no plm code is copied into aptests. Run from the repo root:
#   Rscript scripts/plm_reference.R [library path]
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
library(plm)
lines <- c()
for (cs in c("mid_null", "mid_alpha", "fat_tails", "wide")) {
  f <- as.matrix(read.csv(sprintf("tests/data/%s_r1.csv", cs), header = FALSE))
  r <- as.matrix(read.csv(sprintf("tests/data/%s_r2.csv", cs), header = FALSE))
  t <- nrow(r); n <- ncol(r)
  d <- data.frame(id = rep(1:n, each = t), time = rep(1:t, n), r = c(r), f[rep(1:t, n), , drop = FALSE])
  form <- as.formula(paste("r ~", paste(colnames(f), collapse = " + ")))
  out <- pcdtest(form, data = pdata.frame(d, index = c("id", "time")), test = "cd") # one regression per asset
  lines <- c(lines, sprintf('  "%s": {"stat": %.17g, "pval": %.17g}', cs, out$statistic, out$p.value))
}
lines <- c(sprintf('  "_provenance": {"generated": "%s", "plm": "%s", "R": "%s"}',
                   Sys.Date(), packageVersion("plm"), getRversion()), lines)
writeLines(c("{", paste(lines, collapse = ",\n"), "}"), "tests/data/plm_reference.json")
