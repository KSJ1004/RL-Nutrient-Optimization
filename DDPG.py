"""
PPO.py
Reinforcement learning-based nutrient load optimization (DDPG).

Optimizes tributary-specific TP or TN load reductions to meet a target
water quality at the Changnyeong-Haman (CH) Weir, Nakdong River.

Set NUTRIENT = "TP" or "TN" below.

Site-label note (manuscript labels):
    DG -> HC (Nakdong mainstream) ; GRC4 -> GNC
"""
import pandas as pd
import numpy as np
import gym
from stable_baselines3 import DDPG
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
import optuna
import matplotlib.pyplot as plt

# ============================================================= #
# Configuration
# ============================================================= #
NUTRIENT = "TP"            # "TP" or "TN"
DATA_PATH = "HAW_all_data.csv"

N_TRIALS = 50              # Bayesian optimization trials
TOTAL_TIMESTEPS = 500000   # training timesteps
ALPHA = 1.0                # reward penalty coefficient (sensitivity: 0.5-2.0)

# Policy/value network architecture (manuscript Table A3)
NET_ARCH = [256, 128]

# Target water quality (TP: Korea Class Ib river criterion;
# TN: stringent eutrophication-control benchmark)
TARGET_CONC = {"TP": 0.04, "TN": 0.4}[NUTRIENT]      # mg/L

# Monthly sedimentation rates from local mass balance (Eqs. 3-4)
SED_RATES = {
    "TP": np.array([0.14, 0.14, 0.36, 0.36, 0.36, 0.48,
                    0.48, 0.48, 0.48, 0.36, 0.14, 0.14]),
    "TN": np.array([0.10, 0.10, 0.25, 0.25, 0.25, 0.45,
                    0.45, 0.45, 0.45, 0.25, 0.10, 0.10]),
}[NUTRIENT]

# ============================================================= #
# Load data
# ============================================================= #
data = pd.read_csv(DATA_PATH)
selected_columns = [
    "GSC_TP_LD", "GSC_TN_LD", "GSC_TP", "GSC_TN", "GSC_Q",
    "HG6_TP_LD", "HG6_TN_LD", "HG6_TP", "HG6_TN", "HG6_Q",
    "DG_TP_LD", "DG_TN_LD", "DG_TP", "DG_TN", "DG_Q",        # DG = HC
    "TPC2_TP_LD", "TPC2_TN_LD", "TPC2_TP", "TPC2_TN", "TPC2_Q",
    "NG7_TP_LD", "NG7_TN_LD", "NG7_TP", "NG7_TN", "NG7_Q",
    "GRC4_TP_LD", "GRC4_TN_LD", "GRC4_TP", "GRC4_TN", "GRC4_Q",  # GRC4 = GNC
    "SBC_TP_LD", "SBC_TN_LD", "SBC_TP", "SBC_TN", "SBC_Q",
    "Prec", "Temp", "Solar", "Wind", "RT", "Q", "TP", "TN"
]
data = data[selected_columns]

label_map = {"DG": "HC", "GRC4": "GNC", "HG6": "HG", "TPC2": "TPC",
             "NG7": "NG", "GSC": "GSC", "SBC": "SBC"}
tributary_names = ["GSC", "HG6", "DG", "TPC2", "NG7", "GRC4", "SBC"]


def calculate_target_load(flow_rate):
    """Target nutrient load (kg/day) from flow rate (m3/s)."""
    return TARGET_CONC * flow_rate * 86.4


# ============================================================= #
# Environment
# ============================================================= #
class ReductionEnv(gym.Env):
    def __init__(self, data, sed_rates, tributary_names, nutrient="TP", alpha=ALPHA):
        super(ReductionEnv, self).__init__()
        self.data = data
        self.sed_rates = sed_rates
        self.tributary_names = tributary_names
        self.nutrient = nutrient
        self.other = "TN" if nutrient == "TP" else "TP"
        self.alpha = alpha
        self.current_step = 0
        self.max_steps = len(data) // 10          # 10% of data per episode
        self.action_space = gym.spaces.Box(
            low=0, high=1, shape=(len(tributary_names),), dtype=np.float32)
        numeric = data.select_dtypes(include=[np.number])
        low = np.array([0] * (len(tributary_names) * 3 + 1))
        high = np.array([numeric.max().max()] * (len(tributary_names) * 3 + 1))
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def reset(self):
        self.current_step = 0
        return self._get_observation()

    def _get_observation(self):
        row = self.data.iloc[self.current_step]
        obs = []
        for trib in self.tributary_names:
            obs.extend([row[f"{trib}_{self.nutrient}"],
                        row[f"{trib}_{self.other}"],
                        row[f"{trib}_Q"]])
        obs.append(row["Q"])
        return np.array(obs)

    def step(self, action):
        row = self.data.iloc[self.current_step]

        # Action = reduction ratio RR (0 = no reduction, 1 = complete removal),
        # consistent with manuscript Eq. (2):
        #   L_simulated = sum( L_baseline * (1 - RR) * (1 - SR) )
        baseline_loads, loads = [], []
        for i, trib in enumerate(self.tributary_names):
            conc = row[f"{trib}_{self.nutrient}"]
            flow = row[f"{trib}_Q"]
            baseline_load = conc * flow * 86.4                 # current (pre-reduction) load
            baseline_loads.append(baseline_load)
            loads.append(baseline_load * (1.0 - action[i]))    # post-reduction load

        sedimentation = np.array(loads) * self.sed_rates[self.current_step % 12]
        total_load = sum(loads) - sum(sedimentation)
        target_load = calculate_target_load(row["Q"])

        # Asymmetric reward (Eq. 1): linear below target, exponential penalty above
        eps = 1e-6
        rel_error = (total_load - target_load) / (target_load + eps)
        if total_load <= target_load:
            reward = 1.0 - abs(rel_error)
        else:
            reward = 1.0 - (np.exp(self.alpha * rel_error) - 1.0)

        self.current_step += 1
        done = self.current_step >= (self.max_steps - 1)
        return self._get_observation(), reward, done, {
            "load_error": target_load - total_load,
            "loads": loads,
            "baseline_loads": baseline_loads,
            "target_load": target_load,
            "total_load": total_load
        }


def make_env():
    return ReductionEnv(data, SED_RATES, tributary_names, nutrient=NUTRIENT, alpha=ALPHA)


# ============================================================= #
# Bayesian optimization (Optuna) -- identical protocol for PPO/SAC/DDPG.
# Only the three shared hyperparameters (learning rate, discount factor,
# batch size) are tuned, over identical search ranges. All algorithm-
# specific hyperparameters are kept at their Stable-Baselines3 defaults;
# only the policy/value network architecture is set explicitly (NET_ARCH,
# manuscript Table A3).
# ============================================================= #
def optimize(trial):
    lr = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
    gamma = trial.suggest_float('gamma', 0.8, 0.99)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
    env = DummyVecEnv([make_env])
    model = DDPG('MlpPolicy', env, learning_rate=lr, gamma=gamma,
                batch_size=batch_size,
                policy_kwargs=dict(net_arch=NET_ARCH), verbose=0)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    rewards = []
    state = env.reset()
    for _ in range(len(data)):
        action, _ = model.predict(state)
        state, reward, done, info = env.step(action)
        if isinstance(info, list):
            info = info[0]
        rewards.append(reward)
        if done:
            break
    return np.mean(rewards)


if __name__ == "__main__":
    study = optuna.create_study(direction='maximize')
    study.optimize(optimize, n_trials=N_TRIALS)
    print(f"[DDPG-{NUTRIENT}] Best Hyperparameters:", study.best_params)

    # Train final model
    env = DummyVecEnv([make_env])
    model = DDPG('MlpPolicy', env,
                learning_rate=study.best_params['learning_rate'],
                gamma=study.best_params['gamma'],
                batch_size=study.best_params['batch_size'],
                policy_kwargs=dict(net_arch=NET_ARCH), verbose=1)
    new_logger = configure(f"./logs_DDPG_{NUTRIENT}/", ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    # Evaluate
    rewards, reductions, load_errors = [], [], []
    loads_all, baseline_all, total_loads = [], [], []
    state = env.reset()
    for _ in range(len(data)):
        action, _ = model.predict(state)
        state, reward, done, info = env.step(action)
        if isinstance(info, list):
            info = info[0]
        rewards.append(reward)
        reductions.append(action)
        load_errors.append(info.get("load_error", 0))
        loads_all.append(info.get("loads", []))
        baseline_all.append(info.get("baseline_loads", []))
        total_loads.append(info.get("total_load", 0))
        if done:
            break

    # action = reduction ratio (RR); reduced amount = baseline load * RR
    avg_reduction = np.mean(reductions, axis=0).flatten()
    avg_baseline = np.mean(baseline_all, axis=0)
    avg_reduction_loads = avg_baseline * avg_reduction
    results = {label_map[n]: {"reduction_ratio": round(r, 3),
                              "reduction_load_kg_day": round(l, 3)}
               for n, r, l in zip(tributary_names, avg_reduction, avg_reduction_loads)}

    rmse = np.sqrt(np.mean(np.square(load_errors)))
    rrmse = rmse / (np.mean(total_loads) + 1e-6) * 100

    print(f"[DDPG-{NUTRIENT}] Reduction by site:", results)
    print(f"[DDPG-{NUTRIENT}] Avg Reward:", round(np.mean(rewards), 3))
    print(f"[DDPG-{NUTRIENT}] Avg Load Error:", round(np.mean(load_errors), 3))
    print(f"[DDPG-{NUTRIENT}] RMSE:", round(rmse, 3))
    print(f"[DDPG-{NUTRIENT}] rRMSE (%):", round(rrmse, 2))
