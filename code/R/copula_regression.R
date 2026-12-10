## Bivariate binary copula regression with covariate-dependent association, and its check on the
## published restraint table of Rossouw, Beauregard and Chopin (2026). Requires the R package mvtnorm.
## Run with: Rscript code/R/copula_regression.R

## ---- 1. Bivariate binary copula regression (self-contained) -------------------
library(mvtnorm)
pbvn <- function(h, k, r)               # bivariate normal CDF (TVPACK, accurate in 2D)
  mapply(function(a, b, rr) pmvnorm(upper = c(a, b), corr = matrix(c(1, rr, rr, 1), 2),
                                    algorithm = TVPACK(abseps = 1e-12))[1], h, k, r)
Ccop <- function(u, v, th, family) switch(family,
  gauss    = pbvn(qnorm(u), qnorm(v), th),
  frank    = ifelse(abs(th) < 1e-10, u * v,
                    -log1p(expm1(-th * u) * expm1(-th * v) / expm1(-th)) / th),
  plackett = { s <- 1 + (th - 1) * (u + v)
               ifelse(abs(th - 1) < 1e-10, u * v,
                      (s - sqrt(s^2 - 4 * u * v * th * (th - 1))) / (2 * (th - 1))) })
th_link <- list(gauss = tanh, frank = identity, plackett = exp)

bicop_binary <- function(f1, f2, f3 = ~ 1, data, family = c("gauss", "frank", "plackett"),
                         link = "logit") {
  family <- match.arg(family); Fi <- if (link == "logit") plogis else pnorm
  y1 <- model.response(model.frame(f1, data)); y2 <- model.response(model.frame(f2, data))
  X1 <- model.matrix(f1, data); X2 <- model.matrix(f2, data); Z <- model.matrix(f3, data)
  k1 <- ncol(X1); k2 <- ncol(X2); k3 <- ncol(Z)
  key <- interaction(as.data.frame(cbind(y1, y2, X1, X2, Z)), drop = TRUE)   # collapse patterns
  first <- !duplicated(key); w <- as.vector(table(key)[as.character(key[first])])
  y1 <- y1[first]; y2 <- y2[first]
  X1 <- X1[first, , drop = FALSE]; X2 <- X2[first, , drop = FALSE]; Z <- Z[first, , drop = FALSE]
  nll <- function(par) {
    p1 <- Fi(X1 %*% par[1:k1]); p2 <- Fi(X2 %*% par[k1 + 1:k2])
    th <- th_link[[family]](Z %*% par[k1 + k2 + 1:k3])
    c00 <- Ccop(1 - p1, 1 - p2, th, family)
    pr <- ifelse(y1 == 0 & y2 == 0, c00, ifelse(y1 == 0 & y2 == 1, (1 - p1) - c00,
          ifelse(y1 == 1 & y2 == 0, (1 - p2) - c00, p1 + p2 - 1 + c00)))
    if (any(!is.finite(pr)) || any(pr <= 0)) return(1e10)
    -sum(w * log(pr))
  }
  start <- c(coef(glm(f1, binomial(link), data)), coef(glm(f2, binomial(link), data)), rep(0, k3))
  fit <- optim(start, nll, method = "BFGS", hessian = TRUE,
               control = list(maxit = 2000, reltol = 1e-12))
  nm <- c(paste0("eq1:", colnames(X1)), paste0("eq2:", colnames(X2)), paste0("assoc:", colnames(Z)))
  structure(list(coef = setNames(fit$par, nm), se = setNames(sqrt(diag(solve(fit$hessian))), nm),
                 logLik = -fit$value, AIC = 2 * fit$value + 2 * length(fit$par),
                 family = family, link = link, f = list(f1, f2, f3)), class = "bicop_binary")
}
## P(y1 = 1 | y2 = l, x): location-specific probability of a stranger implied by the joint model
cond_prob <- function(fit, newdata, l) {
  Fi <- if (fit$link == "logit") plogis else pnorm; cf <- fit$coef
  X1 <- model.matrix(delete.response(terms(fit$f[[1]])), newdata)
  X2 <- model.matrix(delete.response(terms(fit$f[[2]])), newdata); Z <- model.matrix(fit$f[[3]], newdata)
  p1 <- Fi(X1 %*% cf[grep("^eq1:", names(cf))]); p2 <- Fi(X2 %*% cf[grep("^eq2:", names(cf))])
  c00 <- Ccop(1 - p1, 1 - p2, th_link[[fit$family]](Z %*% cf[grep("^assoc:", names(cf))]), fit$family)
  if (l == 1) (p1 + p2 - 1 + c00) / p2 else ((1 - p2) - c00) / (1 - p2)
}

## ---- 2. Check on the published restraint table (Table 1 of RBC) --------------------
cnt <- expand.grid(stranger = 0:1, outdoor = 0:1, restraint = 0:1)
cnt$n <- c(154 - 25, 135 - 29, 83 - 21, 68 - 3, 25, 29, 21, 3)   # order of expand.grid
d <- cnt[rep(seq_len(nrow(cnt)), cnt$n), 1:3]
for (fam in c("plackett", "gauss", "frank")) {
  m1 <- bicop_binary(stranger ~ restraint, outdoor ~ restraint, ~ restraint, d, fam)
  m0 <- bicop_binary(stranger ~ restraint, outdoor ~ restraint, ~ 1, d, fam)
  cat(fam, "LR =", round(2 * (m1$logLik - m0$logLik), 2), "\n")   # 14.04, 14.02, 14.04
}
mG <- bicop_binary(stranger ~ restraint, outdoor ~ restraint, ~ restraint, d, "gauss")
cond_prob(mG, data.frame(restraint = c(0, 1)), l = 1)   # P(stranger | outdoor): 0.512, 0.125
cond_prob(mG, data.frame(restraint = c(0, 1)), l = 0)   # P(stranger | indoor):  0.451, 0.537
