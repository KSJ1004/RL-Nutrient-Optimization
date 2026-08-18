# RL-Nutrient-Optimization

Source code for a reinforcement learning-based framework that optimizes
tributary-specific nutrient (TP/TN) load reductions to meet target water
quality at the Changnyeong-Haman (CH) Weir, Nakdong River, South Korea.

The framework couples an interpretable causal analysis ensemble
(RFE-RF, SHAP, GAM) with a deep reinforcement learning agent (PPO,
benchmarked against SAC and DDPG) that learns seasonally and spatially
differentiated nutrient-reduction policies.

## Repository structure

| File | Description |
|------|-------------|
| `requirements.txt` | Python dependencies (pinned versions) |
| `RFE_RF.R` | Random Forest with Recursive Feature Elimination (variable selection; R/caret) |
| `SHAP.py` | XGBoost + SHAP variable-contribution analysis (Python) |
| `GAM.R` | Generalized Additive Model (nonlinear driver analysis; R/mgcv) |
| `PPO.py` | PPO agent for TP/TN load-reduction optimization |
| `SAC.py` | SAC benchmark agent |
| `DDPG.py` | DDPG benchmark agent |

## Site labels

Internal data columns use the following prefixes, mapped to the
manuscript site labels:

| Data column | Manuscript label |
|-------------|------------------|
| `DG` | `HC` (Nakdong mainstream) |
| `GRC4` | `GNC` |
| `HG6` | `HG` |
| `TPC2` | `TPC` |
| `NG7` | `NG` |
| `GSC` | `GSC` |
| `SBC` | `SBC` |

## Installation

```bash
pip install -r requirements.txt
```

Python 3.9 is recommended.

The causal-analysis scripts `RFE_RF.R` and `GAM.R` require R (≥ 4.0)
with the following packages:

```r
install.packages(c("caret", "randomForest", "dplyr",
                   "rBayesianOptimization", "mgcv"))
```

## Usage

Each RL script optimizes one nutrient at a time. Set the `NUTRIENT`
variable at the top of the file to `"TP"` or `"TN"`, then run:

```bash
python PPO.py      # PPO
python SAC.py      # SAC benchmark
python DDPG.py     # DDPG benchmark
```

Causal analysis:

```bash
Rscript RFE_RF.R   # variable selection (R / caret)
python SHAP.py     # SHAP contributions (Python)
Rscript GAM.R      # nonlinear driver analysis (R / mgcv)
```

Each RL script performs Bayesian hyperparameter optimization (Optuna,
50 trials), trains the final policy (500,000 timesteps), and prints
site-specific reduction rates, average reward, load error, RMSE, and
rRMSE.

## Key configuration (aligned with the manuscript)

- Target water quality: TP = 0.04 mg/L, TN = 0.4 mg/L
- Reward: asymmetric structure — linear below target, exponentially
  decreasing penalty above target, controlled by the penalty
  coefficient `ALPHA` (set to 1.0; sensitivity analyzed over 0.5–2.0)
- Action space: 7-dimensional continuous vector (HC + six tributaries),
  each in the 0–1 reduction range
- Sedimentation: monthly rates from local mass balance
- Hyperparameter optimization: Bayesian (Optuna), identical protocol
  and search ranges across PPO, SAC, and DDPG

## Data

Raw weekly water quality and hydrological monitoring data (2014–2022)
are publicly available from the Water Environment Information System of
the Korea Ministry of Climate, Energy, and Environment (KMCEE):
<http://water.nier.go.kr>.

The preprocessed dataset used in this study is archived at Zenodo:
<https://zenodo.org/records/RECORD_ID>  <!-- replace RECORD_ID after publishing -->

## Citation

If you use this code, please cite the associated manuscript
(citation to be added upon publication).
