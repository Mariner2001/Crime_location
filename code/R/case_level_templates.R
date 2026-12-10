## Templates for the analyses proposed for the case-level data (article Section 5).
## They need a data frame 'shid' with one row per case and are not run on the published tables.
## Packages: logistf, GJRM (optional) and BDgraph.
## The functions bicop_binary() and cond_prob() are in copula_regression.R.

## ---- 3. Recommended interaction analysis on the case-level data -------------------
## shid: one row per case with 0/1 variables stranger, outdoor, vuln, targeted, weapon, edged,
##       fellatio, overkill, moved, items, restraint, multisex, female, alone; age (years);
##       country (factor); decade
library(logistf)
beh    <- c("vuln", "targeted", "weapon", "edged", "fellatio", "overkill", "moved", "items",
            "restraint", "multisex")
f_main <- reformulate(c("outdoor", beh, "country", "scale(decade)"), "stranger")
f_int  <- reformulate(c("country", "scale(decade)",
                        paste0("outdoor * (", paste(beh, collapse = " + "), ")")), "stranger")
m_main <- logistf(f_main, data = shid)          # Firth penalised likelihood
m_int  <- logistf(f_int,  data = shid)
anova(m_int, m_main)                            # joint penalised LR test of all interactions
loc_or <- function(fit, b) {                    # location-specific OR with Wald CI
  cf <- coef(fit); V <- vcov(fit); a <- setNames(rep(0, length(cf)), names(cf)); a[b] <- 1
  t(sapply(c(indoor = 0, outdoor = 1), function(o) {
    a2 <- a; a2[paste0("outdoor:", b)] <- o
    est <- sum(a2 * cf); se <- sqrt(drop(t(a2) %*% V %*% a2))
    round(exp(c(OR = est, lo = est - 1.96 * se, hi = est + 1.96 * se)), 2) }))
}
loc_or(m_int, "fellatio")

## ---- 4. Joint model of victim and site choice with GJRM (not run) -------------
## library(GJRM)
## fit <- gjrm(list(stranger ~ vuln + female + alone + country + s(age),
##                  outdoor  ~ vuln + female + alone + country + s(age),
##                           ~ country),                 # equation for the copula parameter
##             data = shid, margins = c("logit", "logit"), copula = "N", model = "B")
## conv.check(fit); summary(fit); AIC(fit)              # refit with copula = "F", "PL", "C0", ...
## copula.prob(fit, y1 = 1, y2 = 1, newdata = nd, cond = 2, intervals = TRUE)  # P(stranger | outdoor)

## ---- 5. Copula Gaussian graphical model of behaviours, by location (exploratory) ----
library(BDgraph)
vars  <- c("stranger", beh)
g_out <- bdgraph(data = shid[shid$outdoor == 1, vars], method = "gcgm", iter = 20000, save = FALSE)
g_in  <- bdgraph(data = shid[shid$outdoor == 0, vars], method = "gcgm", iter = 20000, save = FALSE)
plinks(g_out, round = 2)["stranger", ]           # posterior edge probabilities with 'stranger'
plinks(g_in,  round = 2)["stranger", ]
