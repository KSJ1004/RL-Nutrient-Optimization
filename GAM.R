###############  GAM causal analysis (R / mgcv)  ###############
# Aligned with the manuscript:
#   - Generalized Additive Model (GAM), semiparametric
#   - thin-plate regression splines, basis dimension k = 5
#   - restricted maximum likelihood (REML) estimation
#   - variable significance via F-tests and p-values
#   - overall fit via adjusted R2 and explained deviance
#   - 21 input variables (discharge, TN load, TP load for HC + 6 tributaries)
#
# Site-label note (manuscript labels):
#   DG  -> HC (Nakdong mainstream) ; GRC4 -> GNC
###############################################################

library(mgcv)

## ---- Load data ----
data <- read.csv("HAW_all_data.csv")

## Dependent variable: cyanobacterial cell count
## Predictors: 21 variables (internal CSV prefixes)
selected_features <- c(
  "NG7_Q","NG7_TN_LD","NG7_TP_LD",
  "SBC_Q","SBC_TN_LD","SBC_TP_LD",
  "TPC2_Q","TPC2_TN_LD","TPC2_TP_LD",
  "HG6_Q","HG6_TN_LD","HG6_TP_LD",
  "DG_Q","DG_TN_LD","DG_TP_LD",      # DG = HC (mainstream)
  "GRC4_Q","GRC4_TN_LD","GRC4_TP_LD",# GRC4 = GNC
  "GSC_Q","GSC_TN_LD","GSC_TP_LD"
)

df <- data[, c("Cyano", selected_features)]

## Rename to manuscript labels for reporting
name_map <- c(
  DG_Q="HC_Q", DG_TN_LD="HC_TN_LD", DG_TP_LD="HC_TP_LD",
  GRC4_Q="GNC_Q", GRC4_TN_LD="GNC_TN_LD", GRC4_TP_LD="GNC_TP_LD",
  HG6_Q="HG_Q", HG6_TN_LD="HG_TN_LD", HG6_TP_LD="HG_TP_LD",
  TPC2_Q="TPC_Q", TPC2_TN_LD="TPC_TN_LD", TPC2_TP_LD="TPC_TP_LD",
  NG7_Q="NG_Q", NG7_TN_LD="NG_TN_LD", NG7_TP_LD="NG_TP_LD"
)
cn <- colnames(df)
colnames(df) <- ifelse(cn %in% names(name_map), name_map[cn], cn)

pred_names <- setdiff(colnames(df), "Cyano")

## ---- Build GAM formula: thin-plate splines, k = 5 for each smooth ----
## bs = "tp" is the mgcv default thin-plate regression spline
smooth_terms <- paste0("s(", pred_names, ", bs = 'tp', k = 5)")
gam_formula  <- as.formula(paste("Cyano ~", paste(smooth_terms, collapse = " + ")))

## ---- Fit GAM with REML ----
gam_model <- gam(gam_formula, data = df, method = "REML")

## ---- Results ----
cat("=== GAM summary (F-tests, p-values, Adj. R2, deviance explained) ===\n")
print(summary(gam_model))

## Extract key fit statistics
s <- summary(gam_model)
cat(sprintf("\nAdjusted R2: %.3f\n", s$r.sq))
cat(sprintf("Deviance explained: %.1f%%\n", s$dev.expl * 100))

## Significance table (F and p per smooth term -> Table A5)
cat("\n=== Approximate significance of smooth terms ===\n")
print(s$s.table)

## ---- Optional: partial-effect plots for each smooth term ----
## par(mfrow = c(3, 7))
## plot(gam_model, shade = TRUE, seWithMean = TRUE)
