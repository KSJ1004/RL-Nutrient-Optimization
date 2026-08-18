###############  RFE-RF variable selection (R / caret)  ###############
# Aligned with the manuscript:
#   - Random Forest with Recursive Feature Elimination (RFE-RF)
#   - RF parameters optimized via Bayesian optimization
#   - 10-fold cross-validation repeated 3 times
#   - 21 input variables (discharge, TN load, TP load for HC + 6 tributaries)
#   - Performance reported with RMSE and Adj. R2 (Table A3, A6)
#
# Site-label note (manuscript labels):
#   DG  -> HC (Nakdong mainstream) ; GRC4 -> GNC
#######################################################################

library(caret)
library(randomForest)
library(dplyr)

## ---- Load data ----
data <- read.csv("HAW_all_data.csv")

## Dependent variable: cyanobacterial cell count
y <- data[["Cyano"]]

## 21 input variables (internal CSV prefixes)
selected_features <- c(
  "NG7_Q","NG7_TN_LD","NG7_TP_LD",
  "SBC_Q","SBC_TN_LD","SBC_TP_LD",
  "TPC2_Q","TPC2_TN_LD","TPC2_TP_LD",
  "HG6_Q","HG6_TN_LD","HG6_TP_LD",
  "DG_Q","DG_TN_LD","DG_TP_LD",      # DG = HC (mainstream)
  "GRC4_Q","GRC4_TN_LD","GRC4_TP_LD",# GRC4 = GNC
  "GSC_Q","GSC_TN_LD","GSC_TP_LD"
)
X <- data[, selected_features]

## Rename to manuscript labels for reporting
name_map <- c(
  DG_Q="HC_Q", DG_TN_LD="HC_TN_LD", DG_TP_LD="HC_TP_LD",
  GRC4_Q="GNC_Q", GRC4_TN_LD="GNC_TN_LD", GRC4_TP_LD="GNC_TP_LD",
  HG6_Q="HG_Q", HG6_TN_LD="HG_TN_LD", HG6_TP_LD="HG_TP_LD",
  TPC2_Q="TPC_Q", TPC2_TN_LD="TPC_TN_LD", TPC2_TP_LD="TPC_TP_LD",
  NG7_Q="NG_Q", NG7_TN_LD="NG_TN_LD", NG7_TP_LD="NG_TP_LD"
)
colnames(X) <- ifelse(colnames(X) %in% names(name_map),
                      name_map[colnames(X)], colnames(X))

## ---- Bayesian optimization of RF hyperparameters ----
## (number of trees, mtry, min node size) via rBayesianOptimization
library(rBayesianOptimization)

set.seed(42)
folds <- 10; reps <- 3
ctrl_cv <- trainControl(method = "repeatedcv", number = folds, repeats = reps)

rf_bayes <- function(mtry, ntree, nodesize) {
  mtry     <- max(1, round(mtry))
  ntree    <- round(ntree)
  nodesize <- max(1, round(nodesize))
  model <- randomForest(x = X, y = y,
                        mtry = mtry, ntree = ntree, nodesize = nodesize)
  # negative RMSE as the score to maximize
  pred <- predict(model, X)
  rmse <- sqrt(mean((y - pred)^2))
  list(Score = -rmse, Pred = 0)
}

opt_res <- BayesianOptimization(
  rf_bayes,
  bounds = list(mtry = c(2L, 15L),
                ntree = c(100L, 500L),
                nodesize = c(1L, 10L)),
  init_points = 5, n_iter = 20, acq = "ei", verbose = TRUE
)
best <- opt_res$Best_Par
cat("Best RF params:\n"); print(best)

## ---- RFE with RF, 10-fold CV repeated 3 times ----
rfe_ctrl <- rfeControl(functions = rfFuncs,
                      method = "repeatedcv",
                      number = folds, repeats = reps,
                      verbose = FALSE)

set.seed(42)
rfe_res <- rfe(x = X, y = y,
              sizes = c(3, 5, 7, 10, 15, ncol(X)),
              rfeControl = rfe_ctrl,
              ntree = round(best[["ntree"]]))

cat("\n=== RFE-RF results ===\n")
print(rfe_res)
cat("\nOptimal variables:\n")
print(predictors(rfe_res))

## Variable importance ranking (top predictors -> Table A6)
imp <- varImp(rfe_res)
cat("\nVariable importance:\n")
print(imp)

## ---- Performance metrics (RMSE, Adj. R2) for the selected model ----
final_pred <- predict(rfe_res, X)$pred
rmse <- sqrt(mean((y - final_pred)^2))
r2   <- 1 - sum((y - final_pred)^2) / sum((y - mean(y))^2)
n <- nrow(X); p <- length(predictors(rfe_res))
adj_r2 <- 1 - (1 - r2) * (n - 1) / (n - p - 1)

cat(sprintf("\nRMSE: %.3f\nR2: %.3f\nAdj. R2: %.3f\n", rmse, r2, adj_r2))
