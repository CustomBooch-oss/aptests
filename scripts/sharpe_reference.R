# Sharpe ratios with their standard errors from SharpeR and sandwich, deflated Sharpe ratios from quantstrat and,
# with one trial, PerformanceAnalytics (all GPL or LGPL), used only as an outside check of sharpe_ratio and
# deflated_sharpe: no code of theirs is copied into aptests. quantstrat's function is downloaded and run alone.
# PerformanceAnalytics refuses a negative ratio; none of these is. Run from the repo root:
#   Rscript scripts/sharpe_reference.R [library path]
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1], .libPaths()))
suppressMessages({library(SharpeR); library(sandwich); library(PerformanceAnalytics)})
commit <- "ba6a4c7fd78a605d5c02523a09020a349528696e"
for (e in parse(sprintf("https://raw.githubusercontent.com/braverock/quantstrat/%s/R/deflated.Sharpe.R", commit)))
  if (identical(e[[2]], as.name(".deflatedSharpe"))) eval(e)
rows <- c()
for (cs in c("small_null", "mid_null", "mid_alpha", "fat_tails")) {
  x <- as.matrix(read.csv(sprintf("tests/data/%s_r2.csv", cs), header = FALSE))
  for (j in seq_len(min(3, ncol(x)))) {
    r <- x[, j]
    fits <- list(sr_vcov(r, function(m) vcovHC(m, type = "HC0")),
                 sr_vcov(r, function(m) NeweyWest(m, lag = 3, prewhite = FALSE, adjust = FALSE)))
    # the lags chosen by sandwich, from the influence of each period on the ratio
    v <- mean(r^2) - mean(r)^2
    h <- (r - mean(r)) * mean(r^2) / v^1.5 - (r^2 - mean(r^2)) * mean(r) / (2 * v^1.5)
    chosen <- sqrt(c(lrvar(h, type = "Newey-West", prewhite = FALSE, adjust = FALSE),
                     lrvar(h, type = "Andrews", adjust = FALSE)))
    sr <- as.numeric(fits[[1]]$SR)
    skew <- as.numeric(skewness(r, method = "moment"))
    kurt <- as.numeric(kurtosis(r, method = "moment"))
    one <- ProbSharpeRatio(refSR = 0, n = length(r), sr = sr, sk = skew, kr = kurt,
                           ignore_skewness = FALSE, ignore_kurtosis = FALSE)$sr_prob
    many <- sapply(c(2, 50, 1000), function(m)
      1 - .deflatedSharpe(sr, m, 1 / length(r), skew, kurt, length(r), 1)$p.value)
    given <- 1 - .deflatedSharpe(sr, 50, 0.002, skew, kurt, length(r), 1)$p.value
    values <- c(sr, sapply(fits, function(f) sqrt(f$Ohat[1, 1])), chosen, one, many, given)
    rows <- c(rows, sprintf('    ["%s", %d, %s]', cs, j - 1, paste(sprintf("%.17g", values), collapse = ", ")))
  }
}
versions <- sapply(c("SharpeR", "sandwich", "PerformanceAnalytics"), function(p) as.character(packageVersion(p)))
writeLines(c("{", sprintf('  "_provenance": {"generated": "%s", %s, "quantstrat commit": "%s", "R": "%s"},', Sys.Date(),
                          paste(sprintf('"%s": "%s"', names(versions), versions), collapse = ", "), commit, getRversion()),
             '  "columns": ["data", "column", "sharpe", "se", "se, 3 lags", "se, auto", "se, andrews", "1 trial", "2 trials", "50 trials", "1000 trials", "50 trials, variance 0.002"],',
             '  "cases": [', paste(rows, collapse = ",\n"), "  ]", "}"), "tests/data/sharpe_reference.json")
