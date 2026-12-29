# Kleibergen-Paap rank statistics from the R package fixest (GPL), used only as an outside check of rank_test:
# no fixest code is copied into aptests. Its robust version needs as many returns as factors, so the first
# K assets (K + 1 with an intercept, less the last) of each panel are used. The function comes from the
# development version: that of 0.14.2 is wrong with two or more factors. Run from the repo root:
#   Rscript scripts/fixest_reference.R [library path]
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
library(fixest)
commit <- "29de46a58665457051850f3d73e27618766c1fc1"
source_code <- parse(sprintf("https://raw.githubusercontent.com/lrberge/fixest/%s/R/fitstats.R", commit), encoding = "UTF-8")
is_kp <- vapply(source_code, function(e) length(e) == 3 && identical(as.character(e[[2]]), "kp_stat"), NA)
stopifnot(sum(is_kp) == 1)
assignInNamespace("kp_stat", eval(source_code[[which(is_kp)]][[3]], asNamespace("fixest")), "fixest")
as_estimated <- ssc(K.adj = FALSE, G.adj = FALSE)
lines <- c()
for (cs in c("mid_null", "mid_alpha", "wide")) for (intercept in c(FALSE, TRUE)) for (lags in c(0, 1, 4)) {
  f <- as.matrix(read.csv(sprintf("tests/data/%s_r1.csv", cs), header = FALSE)); k <- ncol(f)
  r <- as.matrix(read.csv(sprintf("tests/data/%s_r2.csv", cs), header = FALSE))
  r <- if (intercept) r[, 1:k] - r[, k + 1] else r[, 1:k]
  d <- data.frame(y = sin(1:nrow(f)), f, r, time = 1:nrow(f), id = 1) # y plays no part in the statistic
  fs <- paste0("f", 1:k); rs <- paste0("r", 1:k); names(d)[2:(2 * k + 1)] <- c(fs, rs)
  form <- as.formula(sprintf("y ~ 1 | %s ~ %s", paste(rs, collapse = "+"), paste(fs, collapse = "+")))
  vcov <- if (lags == 0) "hetero" else vcov_NW(lag = lags, unit = ~id, time = ~time, ssc = as_estimated)
  out <- fitstat(feols(form, d, vcov = vcov, ssc = as_estimated), "kpr", simplify = TRUE)
  lines <- c(lines, sprintf('  "%s/%s/%d": {"stat": %.17g, "pval": %.17g}', cs, if (intercept) "intercept" else "none",
                            lags, out$stat * k, out$p)) # fixest divides by the number of instruments
}
lines <- c(sprintf('  "_provenance": {"generated": "%s", "fixest": "%s", "kp_stat": "%s", "R": "%s"}',
                   Sys.Date(), packageVersion("fixest"), commit, getRversion()), lines)
writeLines(c("{", paste(lines, collapse = ",\n"), "}"), "tests/data/fixest_reference.json")
