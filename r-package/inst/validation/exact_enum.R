# =============================================================================
#  exact_enum.R  -  helpers for exact_oc.R
#
#  1. null_point(): a cell-probability vector p0 on the null surface g(p0) =
#     theta_0 for every multinomial data-generating process, so that the
#     finite-sample calibration draws its null data from a genuine null
#     distribution instead of re-centring the alternative.
#       4-cell confusion matrices  mass is moved between TP and FN (the
#                                  "sensitivity" path) or between TN and FP
#                                  (the "specificity" path), in whichever
#                                  direction reaches theta_0; the degrading
#                                  direction (TP -> FN, TN -> FP) is the path of
#                                  the score test in the package, the improving
#                                  direction (FN -> TP, FP -> TN) is used for
#                                  error-type metrics whose null value is better
#                                  than the planning value
#       k x k tables (and any     the table on the null surface closest to the
#       other multinomial p)       planning table in Kullback-Leibler
#                                  divergence D(p1 || p0) (penalised BFGS on the
#                                  softmax scale, then a one-dimensional root
#                                  along the segment p1 -> p0 so that
#                                  g(p0) = theta_0 to machine precision)
#
#  2. exact_prop(): the exact finite-sample distribution of the Wald pivot for
#     the metrics that are a single proportion X / M, where M is a margin of the
#     confusion matrix (M ~ Binomial(n, pi_M), X | M ~ Binomial(M, theta)) or
#     M = n.  For these metrics the plug-in standard error reduces to
#     sqrt(est (1 - est) / M), so |T| = |X/M - theta_0| / se is a function of
#     (X, M) only and P(|T| > c) is a finite double sum of binomial
#     probabilities.  The calibrated critical value, the size, the power and the
#     calibrated n therefore carry no Monte Carlo error; the size is at most
#     alpha and is reported exactly (discreteness).  Conventions match pivot()
#     in exact_oc.R: M = 0 (estimate undefined) is excluded and the remaining
#     mass renormalised; se = 0 with est != theta_0 gives |T| = Inf (reject),
#     se = 0 with est = theta_0 gives |T| = 0.
#
#  Sourced by exact_oc.R; needs the package loaded and oc_catalogue.R sourced.
# =============================================================================

# ---- 1. null point ----------------------------------------------------------

.path_root <- function(p, g, target, path, improve) {
  # one-dimensional move along the sensitivity or specificity path
  shift <- if (path == "sensitivity") function(t) cell_prob(p[1] - t, p[2], p[3] + t, p[4])
           else                        function(t) cell_prob(p[1], p[2] + t, p[3], p[4] - t)
  # degrade: t in (0, hi); improve: t in (lo, 0)
  if (!improve) { lo <- 0; hi <- (if (path == "sensitivity") p[1] else p[4]) * (1 - 1e-8) }
  else          { hi <- 0; lo <- -(if (path == "sensitivity") p[3] else p[2]) * (1 - 1e-8) }
  f <- function(t) g(shift(t)) - target
  flo <- f(lo); fhi <- f(hi)
  if (!is.finite(flo) || !is.finite(fhi) || flo * fhi > 0) return(NULL)
  t0 <- stats::uniroot(f, c(lo, hi), tol = 1e-14)$root
  shift(t0)
}

kl_project <- function(p, g, target) {
  p <- as.numeric(p); K <- length(p)
  obj <- function(z, M) {
    q <- exp(z - max(z)); q <- q / sum(q)
    sum(p * log(p / q)) + M * (g(q) - target)^2
  }
  z <- log(p)
  for (M in c(1e2, 1e4, 1e6, 1e8))
    z <- stats::optim(z, obj, M = M, method = "BFGS", control = list(maxit = 1000, reltol = 1e-15))$par
  q <- exp(z - max(z)); q <- q / sum(q)
  # polish: exact root along the segment p -> q (q is within ~1e-6 of the surface)
  h <- function(t) g(p + t * (q - p)) - target
  br <- c(0, 1)
  while (h(br[1]) * h(br[2]) > 0 && br[2] < 3 && all(p + br[2] * 1.2 * (q - p) > 0)) br[2] <- br[2] * 1.2
  if (h(br[1]) * h(br[2]) > 0) return(q)      # keep the optimiser's point (|g - target| ~ 1e-6)
  t0 <- stats::uniroot(h, br, tol = 1e-15)$root
  q <- p + t0 * (q - p)
  if (any(q <= 0)) return(NULL)
  q / sum(q)
}

#' Null point for a multinomial simulator.  Returns list(p0, path) or NULL.
null_point <- function(p, g, target) {
  p <- as.numeric(p)
  if (length(p) == 4) {
    for (pth in c("sensitivity", "specificity")) {
      q <- tryCatch(.path_root(p, g, target, pth, improve = FALSE), error = function(e) NULL)
      if (!is.null(q)) return(list(p0 = q, path = pth))
    }
    for (pth in c("sensitivity", "specificity")) {
      q <- tryCatch(.path_root(p, g, target, pth, improve = TRUE), error = function(e) NULL)
      if (!is.null(q)) return(list(p0 = q, path = paste(pth, "(improved)")))
    }
  }
  q <- tryCatch(kl_project(p, g, target), error = function(e) NULL)
  if (!is.null(q) && abs(g(q) - target) < 1e-9) return(list(p0 = q, path = "KL projection"))
  NULL
}

# ---- 2. exact enumeration for single-proportion metrics ---------------------

# numerator cells A and margin cells B (indices into the simulator's p vector);
# 4-cell order is (TP, FP, FN, TN); k x k tables are stored column-major with the
# diagonal at positions 1, k + 2, 2k + 3, ...
PROP_SPEC <- list(
  accuracy             = list(A = c(1, 4), B = 1:4),
  sensitivity          = list(A = 1, B = c(1, 3)),
  ior                  = list(A = 1, B = c(1, 3)),
  class_error          = list(A = 3, B = c(1, 3)),
  specificity          = list(A = 4, B = c(2, 4)),
  ppv                  = list(A = 1, B = c(1, 2)),
  false_discovery_rate = list(A = 2, B = c(1, 2)),
  false_referral_rate  = list(A = 2, B = c(1, 2)),
  npv                  = list(A = 4, B = c(3, 4)),
  false_omission_rate  = list(A = 3, B = c(3, 4)),
  micro_precision      = list(A = "diag", B = "all"),
  micro_recall         = list(A = "diag", B = "all"),
  micro_f1             = list(A = "diag", B = "all")
)
prop_spec <- function(nm, K) {
  s <- PROP_SPEC[[nm]]; if (is.null(s)) return(NULL)
  k <- as.integer(round(sqrt(K)))
  if (identical(s$A, "diag")) s$A <- seq(1, K, by = k + 1)
  if (identical(s$B, "all"))  s$B <- seq_len(K)
  s
}

#' Exact distribution of |T| for X/M at sample size n.
#' p: cell probabilities generating the data; spec: A, B; theta0: null value.
#' Returns a function P(c) = P(|T| > c) and the atoms needed for the quantile.
exact_prop <- function(n, p, spec, theta0, tail = 1e-13) {
  pB <- sum(p[spec$B]); th <- sum(p[spec$A]) / pB
  if (pB >= 1 - 1e-12) { ms <- n; wm <- 1 }
  else {
    ms <- 0:n; wm <- stats::dbinom(ms, n, pB)
    keep <- wm > tail & ms > 0                      # M = 0: estimate undefined, excluded
    ms <- ms[keep]; wm <- wm[keep] / sum(wm[keep])
  }
  # atoms: for each m, x = 0..m; T(x, m)
  Tfun <- function(m) {
    x <- 0:m; est <- x / m; se <- sqrt(est * (1 - est) / m); d <- abs(est - theta0)
    ifelse(se > 0, d / se, ifelse(d > 0, Inf, 0))
  }
  list(
    prob_exceed = function(c) {                     # P(|T| > c)
      s <- 0
      for (i in seq_along(ms)) { m <- ms[i]; s <- s + wm[i] * sum(stats::dbinom(0:m, m, th)[Tfun(m) > c]) }
      s
    },
    quantile = function(alpha) {                    # smallest attained c with P(|T| > c) <= alpha
      # collect atoms with non-negligible mass, sort, cumulate
      Ts <- numeric(0); Ws <- numeric(0)
      for (i in seq_along(ms)) {
        m <- ms[i]; w <- wm[i] * stats::dbinom(0:m, m, th); kp <- w > tail
        Ts <- c(Ts, Tfun(m)[kp]); Ws <- c(Ws, w[kp])
      }
      u <- sort(unique(Ts)); idx <- match(Ts, u)
      mass <- vapply(split(Ws, idx), sum, numeric(1))        # mass at each atom, in the order of u
      above <- sum(mass) - cumsum(mass)                        # P(|T| > u[j])
      u[which(above <= alpha + 1e-15)[1]]
    })
}

#' Calibrated critical value, exact size and power for a single-proportion metric.
exact_prop_oc <- function(n, p1, p0, spec, theta0, alpha) {
  null <- exact_prop(n, p0, spec, theta0); alt <- exact_prop(n, p1, spec, theta0)
  cstar <- null$quantile(alpha)
  list(crit = cstar, size = null$prob_exceed(cstar), power = alt$prob_exceed(cstar))
}

#' Smallest n with exact power >= target (integer search from a bracket).
exact_prop_n <- function(n_start, p1, p0, spec, theta0, alpha, target, n_min = 2, n_max = 60000) {
  pw <- function(n) exact_prop_oc(n, p1, p0, spec, theta0, alpha)$power
  lo <- NA; hi <- NA
  if (pw(n_start) >= target) {
    hi <- n_start; cand <- n_start
    repeat { cand <- max(n_min, floor(cand * 0.9)); if (pw(cand) < target || cand == n_min) { lo <- cand; break }; hi <- cand }
    if (lo == hi) lo <- lo - 1
  } else {
    lo <- n_start; cand <- n_start
    repeat { cand <- ceiling(cand * 1.1); if (cand > n_max) return(NA); if (pw(cand) >= target) { hi <- cand; break }; lo <- cand }
  }
  while (hi - lo > 1) { mid <- floor((lo + hi) / 2); if (pw(mid) >= target) hi <- mid else lo <- mid }
  hi
}
