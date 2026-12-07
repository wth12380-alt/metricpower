# Exact (simulation-calibrated) operating characteristics of the folded-normal test for volumetric
# similarity, the test the package uses for this metric (exact_oc.R calibrates a non-studentized
# pivot, which is not that test). Null calibration: data at the null operating point p0 on the
# sensitivity path; pivot = equal-tailed p-value of the folded-normal test with plug-in s and D.
# Run from validation/: Rscript exact_oc_vs_folded.R. Output goes into the volumetric_similarity
# row of exact_oc.csv (method "null-simulated, folded test").
suppressMessages(library(metricpower))
source("oc_catalogue.R")
set.seed(20241202)
ALPHA <- 0.05; POWER <- 0.80; REPS <- 20000
p1 <- c(tp = 0.35, fp = 0.10, fn = 0.15, tn = 0.40)
vs <- function(p) 1 - abs(p[2] - p[3]) / (2 * p[1] + p[2] + p[3])
th1 <- vs(p1); delta <- 0.10 * th1; th0 <- th1 - delta
p0 <- cell_prob_at_metric(p = p1, name = "volumetric_similarity", target = th0, path = "sensitivity")
cat("theta1", th1, "theta0", th0, "p0", round(p0, 4), "VS(p0)", vs(p0), "\n")
n_asym <- n_for_power_vs_folded(p1, delta, alpha = ALPHA, power = POWER); cat("n_asym", n_asym, "\n")
a <- c(0, 1, -1, 0); b <- c(2, 1, 1, 0)
fcdf <- metricpower:::vs_folded_cdf
# equal-tailed p-value of the folded-normal test, one value per replicate column of Q
pvals <- function(Q, n, theta0) {
  A  <- abs(colSums(a * Q)); Dq <- colSums(b * Q)
  va <- colSums(a^2 * Q) - A^2               # a' Sig a with Sig = diag(q) - qq'  (a'q = ±A)
  s  <- sqrt(pmax(va, 1e-12) / n); mu0 <- Dq * (1 - theta0)
  Fv <- fcdf(A, mu0, s)
  2 * pmin(Fv, 1 - Fv)
}
draw <- function(p, n, reps) stats::rmultinom(reps, n, p) / n
run <- function(n, reps = REPS) {
  u0 <- pvals(draw(p0, n, reps), n, th0)           # null-simulated: data at p0, H0 = theta0
  cstar <- stats::quantile(u0, ALPHA, names = FALSE)
  u1 <- pvals(draw(p1, n, reps), n, th0)           # data at the truth, H0 = theta0
  u0b <- pvals(draw(p0, n, reps), n, th0)          # independent null sample
  c(crit = cstar, power_asym = mean(u1 < ALPHA), power_exact = mean(u1 < cstar),
    type1_asym = mean(u0b < ALPHA), type1_exact = mean(u0b < cstar))
}
r <- run(n_asym); print(round(r, 4))
# smallest n with exact power >= 0.80
lo <- 2; hi <- n_asym
if (r[["power_exact"]] >= POWER) { while (run(max(2, floor(hi * 0.8)), 5000)[["power_exact"]] >= POWER && hi > 4) hi <- max(2, floor(hi * 0.8)); lo <- max(2, floor(hi * 0.8)) } else { lo <- n_asym; hi <- n_asym; while (run(hi, 5000)[["power_exact"]] < POWER) { lo <- hi; hi <- ceiling(hi * 1.25) } }
while (hi - lo > 1) { mid <- (lo + hi) %/% 2; if (run(mid, 5000)[["power_exact"]] >= POWER) hi <- mid else lo <- mid }
n_exact <- hi; rr <- run(n_exact)
cat("n_exact", n_exact, "ratio n/n_exact", round(n_asym / n_exact, 3), "\n"); print(round(rr, 4))
# also: type I of the nominal folded test when H0 is the truth (as in Table S2a)
u <- pvals(draw(p1, n_asym, REPS), n_asym, th1); cat("type1 at truth (Table S2a definition)", mean(u < ALPHA), "\n")
