"""
PPO.py
Reinforcement learning-based nutrient load optimization (PPO).

Optimizes tributary-specific TP or TN load reductions to meet a target
water quality at the Changnyeong-Haman (CH) Weir, Nakdong River.

Set NUTRIENT = "TP" or "TN" below.

Site-label note (manuscript labels):
    DG -> HC (Nakdong mainstream) ; GRC4 -> GNC
"""
import pandas as pd
import numpy as np
import gym
from gym.utils import seeding
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
import optuna

# ============================================================= #
# Configuration
# ============================================================= #
NUTRIENT = "TP"            # "TP" or "TN"
DATA_PATH = "HAW_all_data.csv"

N_TRIALS = 50              # Bayesian optimization trials
TOTAL_TIMESTEPS = 500000   # training timesteps
EPISODE_FRACTION = 0.10    # 10% of total data per training episode
ALPHA = 1.0                # reward penalty coefficient (sensitivity: 0.5-2.0)
SEED = 42                  # fixed for reproducible public runs

# Policy/value network architecture (manuscript Table A3)
NET_ARCH = [128, 128]

# Target water quality (TP: Korea Class Ib river criterion;
# TN: stringent eutrophication-control benchmark)
TARGET_CONC = {"TP": 0.04, "TN": 0.4}[NUTRIENT]  # mg/L

# Monthly sedimentation rates from local mass balance (Eqs. 3-4)
SED_RATES = {
    "TP": np.array([0.14, 0.14, 0.36, 0.36, 0.36, 0.48,
                    0.48, 0.48, 0.48, 0.36, 0.14, 0.14]),
    "TN": np.array([0.10, 0.10, 0.25, 0.25, 0.25, 0.45,
                    0.45, 0.45, 0.45, 0.25, 0.10, 0.10]),
}[NUTRIENT]

# Site order used by the 7-dimensional action vector
TRIBUTARY_NAMES = ["GSC", "HG6", "DG", "TPC2", "NG7", "GRC4", "SBC"]
LABEL_MAP = {"DG": "HC", "GRC4": "GNC", "HG6": "HG", "TPC2": "TPC",
             "NG7": "NG", "GSC": "GSC", "SBC": "SBC"}

# Manuscript 43-dimensional state:
# 7 sites x [TP, TN, TP load, TN load, Q] = 35
# CH target-site [TP, TN, Q, RT, Prec, Temp, Solar, Wind] = 8
SITE_STATE_VARS = ["TP", "TN", "TP_LD", "TN_LD", "Q"]
STATE_COLUMNS = [f"{site}_{var}" for site in TRIBUTARY_NAMES for var in SITE_STATE_VARS]
STATE_COLUMNS += ["TP", "TN", "Q", "RT", "Prec", "Temp", "Solar", "Wind"]
assert len(STATE_COLUMNS) == 43

np.random.seed(SEED)

# ============================================================= #
# Load and validate data
# ============================================================= #
raw_data = pd.read_csv(DATA_PATH)

# Use the actual calendar month for seasonal sedimentation. If a month
# column is absent but a date column is available, derive month from date.
if "month" not in raw_data.columns:
    if "date" not in raw_data.columns:
        raise ValueError("HAW_all_data.csv must contain either 'month' or 'date'.")
    raw_data["month"] = pd.to_datetime(raw_data["date"]).dt.month

# Observed target-site loads are used for RMSE/rRMSE. Derive them only if
# the compiled dataset does not already contain the load columns.
for nutrient in ("TP", "TN"):
    load_col = f"{nutrient}_LD"
    if load_col not in raw_data.columns:
        raw_data[load_col] = raw_data[nutrient] * raw_data["Q"] * 86.4

required_columns = STATE_COLUMNS + ["month", "TP_LD", "TN_LD"]
missing_columns = [c for c in required_columns if c not in raw_data.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

data = raw_data[required_columns].copy().reset_index(drop=True)

if data[required_columns].isna().any().any():
    bad = data[required_columns].columns[data[required_columns].isna().any()].tolist()
    raise ValueError(
        "Missing values detected in required RL variables. "
        f"Handle them using the same preprocessing as the manuscript before training: {bad}"
    )


def calculate_target_load(flow_rate):
    """Target nutrient load (kg/day) from flow rate (m3/s)."""
    return TARGET_CONC * flow_rate * 86.4


# ============================================================= #
# Environment
# ============================================================= #
class ReductionEnv(gym.Env):
    """Weekly nutrient-reduction environment aligned with the manuscript."""

    def __init__(self, data, sed_rates, tributary_names, nutrient="TP",
                 alpha=ALPHA, episode_fraction=EPISODE_FRACTION,
                 random_start=True, seed=SEED):
        super(ReductionEnv, self).__init__()
        self.data = data.reset_index(drop=True)
        self.sed_rates = sed_rates
        self.tributary_names = tributary_names
        self.nutrient = nutrient
        self.alpha = alpha
        self.random_start = random_start
        self.episode_fraction = episode_fraction

        if not 0 < episode_fraction <= 1.0:
            raise ValueError("episode_fraction must be in (0, 1].")

        self.episode_length = (
            len(self.data)
            if not self.random_start
            else max(2, int(np.floor(len(self.data) * self.episode_fraction)))
        )
        self.current_step = 0
        self.episode_end = len(self.data)

        self.action_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(len(tributary_names),), dtype=np.float32
        )

        # Build a 43-D observation space from the exact state variables.
        state_values = self.data[STATE_COLUMNS].to_numpy(dtype=np.float32)
        low = state_values.min(axis=0)
        high = state_values.max(axis=0)
        high = np.where(high <= low, low + 1e-6, high)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        self.seed(seed)

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def _random_start_index(self):
        max_start = len(self.data) - self.episode_length
        if max_start <= 0:
            return 0
        if hasattr(self.np_random, "integers"):
            return int(self.np_random.integers(0, max_start + 1))
        return int(self.np_random.randint(0, max_start + 1))

    def reset(self):
        # Training episodes use random contiguous 10% windows so that the
        # complete 2014-2022 record can be sampled across episodes.
        start = self._random_start_index() if self.random_start else 0
        self.current_step = start
        self.episode_end = min(start + self.episode_length, len(self.data))
        return self._get_observation(self.current_step)

    def _get_observation(self, index):
        row = self.data.iloc[index]
        return row[STATE_COLUMNS].to_numpy(dtype=np.float32)

    def step(self, action):
        row = self.data.iloc[self.current_step]
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        action = np.clip(action, 0.0, 1.0)

        # Action = reduction ratio RR (0 = no reduction, 1 = complete removal),
        # consistent with manuscript Eq. (2):
        #   L_simulated = sum(L_baseline * (1 - RR) * (1 - SR_month))
        baseline_loads = []
        post_reduction_loads = []
        for i, site in enumerate(self.tributary_names):
            baseline_load = float(row[f"{site}_{self.nutrient}_LD"])
            baseline_loads.append(baseline_load)
            post_reduction_loads.append(baseline_load * (1.0 - action[i]))

        # Calendar-month sedimentation indexing (January=0, ..., December=11).
        month = int(row["month"])
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid month value {month} at row {self.current_step}")
        sed_rate = float(self.sed_rates[month - 1])

        post_reduction_loads = np.asarray(post_reduction_loads, dtype=np.float64)
        simulated_load = float(np.sum(post_reduction_loads * (1.0 - sed_rate)))
        target_load = float(calculate_target_load(row["Q"]))
        observed_load = float(row[f"{self.nutrient}_LD"])

        # Asymmetric reward (Eq. 1): linear below target, exponential penalty above.
        eps = 1e-6
        rel_error = (simulated_load - target_load) / (target_load + eps)
        if simulated_load <= target_load:
            reward = 1.0 - abs(rel_error)
        else:
            reward = 1.0 - (np.exp(self.alpha * rel_error) - 1.0)

        target_error = simulated_load - target_load
        target_error_pct = abs(target_error) / (target_load + eps) * 100.0
        observed_error = simulated_load - observed_load

        info = {
            "target_error": target_error,
            "target_error_pct": target_error_pct,
            "observed_error": observed_error,
            "observed_load": observed_load,
            "baseline_loads": np.asarray(baseline_loads, dtype=np.float64),
            "simulated_load": simulated_load,
            "target_load": target_load,
            "month": month,
            "sedimentation_rate": sed_rate,
        }

        self.current_step += 1
        done = self.current_step >= self.episode_end

        # Gym 0.21 requires an observation even on terminal transitions.
        next_index = min(self.current_step, len(self.data) - 1)
        next_obs = self._get_observation(next_index)
        return next_obs, float(reward), done, info


def make_env(training=True, seed=SEED):
    return ReductionEnv(
        data,
        SED_RATES,
        TRIBUTARY_NAMES,
        nutrient=NUTRIENT,
        alpha=ALPHA,
        episode_fraction=EPISODE_FRACTION if training else 1.0,
        random_start=training,
        seed=seed,
    )


# ============================================================= #
# Bayesian optimization (Optuna)
# Only the three shared hyperparameters (learning rate, discount factor,
# batch size) are tuned over identical search ranges. Algorithm-specific
# parameters are fixed and the network architecture is predefined.
# ============================================================= #
def optimize(trial):
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    gamma = trial.suggest_float("gamma", 0.80, 0.99)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])

    env = DummyVecEnv([lambda: make_env(training=True, seed=SEED)])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=lr,
        gamma=gamma,
        batch_size=batch_size,
        policy_kwargs=dict(net_arch=NET_ARCH),
        seed=SEED,
        verbose=0,
        n_steps=2048,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.6,
        max_grad_norm=0.5,
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    rewards = []
    state = env.reset()
    for _ in range(max(2, int(np.floor(len(data) * EPISODE_FRACTION)))):
        action, _ = model.predict(state, deterministic=True)
        state, reward, done, _ = env.step(action)
        rewards.append(float(np.asarray(reward).reshape(-1)[0]))
        if bool(np.asarray(done).reshape(-1)[0]):
            break
    env.close()
    return float(np.mean(rewards))


def evaluate_model(model):
    """Evaluate the trained policy over the full chronological record."""
    eval_env = DummyVecEnv([lambda: make_env(training=False, seed=SEED)])
    state = eval_env.reset()

    rewards = []
    reductions = []
    target_errors = []
    target_error_pcts = []
    observed_errors = []
    observed_loads = []
    baseline_all = []

    for _ in range(len(data)):
        action, _ = model.predict(state, deterministic=True)
        state, reward, done, info = eval_env.step(action)
        info0 = info[0] if isinstance(info, list) else info

        rewards.append(float(np.asarray(reward).reshape(-1)[0]))
        reductions.append(np.asarray(action).reshape(-1))
        target_errors.append(float(info0["target_error"]))
        target_error_pcts.append(float(info0["target_error_pct"]))
        observed_errors.append(float(info0["observed_error"]))
        observed_loads.append(float(info0["observed_load"]))
        baseline_all.append(np.asarray(info0["baseline_loads"], dtype=np.float64))

        if bool(np.asarray(done).reshape(-1)[0]):
            break

    eval_env.close()

    reductions = np.asarray(reductions, dtype=np.float64)
    baseline_all = np.asarray(baseline_all, dtype=np.float64)

    avg_reduction = np.mean(reductions, axis=0)
    avg_baseline = np.mean(baseline_all, axis=0)
    avg_reduction_loads = avg_baseline * avg_reduction

    results = {
        LABEL_MAP[name]: {
            "reduction_ratio": round(float(r), 3),
            "reduction_load_kg_day": round(float(load), 3),
        }
        for name, r, load in zip(TRIBUTARY_NAMES, avg_reduction, avg_reduction_loads)
    }

    # rRMSE follows the manuscript wording: RMSE between agent-simulated
    # and observed target-site loads, normalized by the observed mean load.
    observed_errors = np.asarray(observed_errors, dtype=np.float64)
    observed_loads = np.asarray(observed_loads, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(np.square(observed_errors))))
    rrmse = rmse / (float(np.mean(observed_loads)) + 1e-6) * 100.0

    return {
        "results": results,
        "avg_reward": float(np.mean(rewards)),
        "avg_target_error_kg_day": float(np.mean(target_errors)),
        "avg_target_error_pct": float(np.mean(target_error_pcts)),
        "rmse_observed_kg_day": rmse,
        "rrmse_pct": rrmse,
    }


if __name__ == "__main__":
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(optimize, n_trials=N_TRIALS)
    print(f"[PPO-{NUTRIENT}] Best Hyperparameters:", study.best_params)

    # Train final model with the selected shared hyperparameters.
    env = DummyVecEnv([lambda: make_env(training=True, seed=SEED)])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=study.best_params["learning_rate"],
        gamma=study.best_params["gamma"],
        batch_size=study.best_params["batch_size"],
        policy_kwargs=dict(net_arch=NET_ARCH),
        seed=SEED,
        verbose=1,
        n_steps=2048,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.6,
        max_grad_norm=0.5,
    )
    new_logger = configure("./logs_PPO_" + NUTRIENT + "/", ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    metrics = evaluate_model(model)

    print(f"[PPO-{NUTRIENT}] Reduction by site:", metrics["results"])
    print(f"[PPO-{NUTRIENT}] Avg Reward:", round(metrics["avg_reward"], 3))
    print(f"[PPO-{NUTRIENT}] Avg Target Load Error (kg/day):",
          round(metrics["avg_target_error_kg_day"], 3))
    print(f"[PPO-{NUTRIENT}] Avg Target Error (%):",
          round(metrics["avg_target_error_pct"], 2))
    print(f"[PPO-{NUTRIENT}] RMSE vs observed load (kg/day):",
          round(metrics["rmse_observed_kg_day"], 3))
    print(f"[PPO-{NUTRIENT}] rRMSE (%):", round(metrics["rrmse_pct"], 2))

    env.close()
