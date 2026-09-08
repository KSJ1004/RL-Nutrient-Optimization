# RL-Nutrient-Optimization

Source code for a reinforcement learning-based framework that optimizes
tributary-specific nutrient (TP/TN) load reductions to meet target water
quality at the Changnyeong-Haman (CH) Weir, Nakdong River, South Korea.

The framework couples an interpretable statistical/machine-learning
ensemble (RFE-RF, SHAP, GAM) for environmental driver analysis with a
deep reinforcement learning agent (PPO, benchmarked against SAC and
DDPG) that learns seasonally and spatially differentiated
nutrient-reduction policies.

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

The environmental driver-analysis scripts `RFE_RF.R` and `GAM.R` require
R (≥ 4.0) with the following packages:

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

Environmental driver analysis:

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

- Target water quality: TP = 0.04 mg/L (Korea Class Ib river criterion),
  TN = 0.4 mg/L (stringent eutrophication-control benchmark)
- Reward: asymmetric structure — linear below target, exponentially
  decreasing penalty above target, controlled by the penalty
  coefficient `ALPHA` (set to 1.0; sensitivity analyzed over 0.5–2.0)
- Action space: 7-dimensional continuous vector (HC + six tributaries),
  each a reduction ratio in the 0–1 range, where 0 = no reduction and
  1 = complete removal (manuscript Eq. 2); the post-reduction load is
  `baseline_load * (1 - reduction_ratio) * (1 - sedimentation_rate)`
- Sedimentation: monthly rates from local mass balance
- Network architecture (manuscript Table A3): PPO `[128, 128]`,
  SAC `[256, 256]`, DDPG `[256, 128]`, set via `policy_kwargs`
- Hyperparameter optimization: Bayesian (Optuna) with an identical
  optimization budget (50 trials, 500,000 timesteps) and identical
  search ranges for the shared hyperparameters (learning rate
  1e-5–1e-3 log-scaled, discount factor 0.80–0.99, batch size
  {32, 64, 128, 256}) across PPO, SAC, and DDPG. All algorithm-specific
  hyperparameters were held at their Stable-Baselines3 default values.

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
