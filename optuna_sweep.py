"""
Phase 4 Tier-1 Upgrade: Optuna Hyperparameter Sweep
=====================================================

Implements item #11 (sweeps over lr, clip eps, entropy beta, hidden_dim,
gamma) via Optuna. Each trial trains a short PPO run and reports mean
episode coverage as the objective to maximise.

Usage:
    pip install optuna

    python optuna_sweep.py --trials 30 --timesteps_per_trial 200000
"""
from __future__ import annotations

import argparse

import numpy as np
import optuna
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from bead_gym_env import BeadTraceEnv
from callbacks import EntropyAnnealCallback


class CoverageTracker(BaseCallback):
    """Records coverage from `info` dicts to compute a final score."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.coverages: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "coverage" in info:
                self.coverages.append(info["coverage"])
        return True

    def mean_recent_coverage(self, n: int = 50) -> float:
        if not self.coverages:
            return 0.0
        return float(np.mean(self.coverages[-n:]))


def make_objective(image_path, timesteps_per_trial, n_envs):
    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        clip_range = trial.suggest_float("clip_range", 0.1, 0.3)
        ent_start = trial.suggest_float("ent_start", 0.001, 0.05, log=True)
        ent_final = trial.suggest_float("ent_final", 0.0001, ent_start)
        hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256, 512])
        gamma = trial.suggest_float("gamma", 0.95, 0.999)

        def env_fn():
            return Monitor(BeadTraceEnv(image_path=image_path, seed=42))

        vec_env = DummyVecEnv([env_fn for _ in range(n_envs)])

        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=lr,
            n_steps=1024,
            batch_size=128,
            n_epochs=10,
            gamma=gamma,
            gae_lambda=0.95,
            clip_range=clip_range,
            ent_coef=ent_start,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[hidden_dim, hidden_dim],
                                              vf=[hidden_dim, hidden_dim])),
            verbose=0,
        )

        entropy_cb = EntropyAnnealCallback(
            beta_start=ent_start, beta_final=ent_final,
            total_timesteps=timesteps_per_trial,
        )
        tracker = CoverageTracker()

        model.learn(
            total_timesteps=timesteps_per_trial,
            callback=[entropy_cb, tracker],
            progress_bar=False,
        )

        score = tracker.mean_recent_coverage(n=50)
        return score

    return objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--timesteps_per_trial", type=int, default=200_000)
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--study_name", type=str, default="bead_ppo_sweep")
    parser.add_argument("--storage", type=str, default="sqlite:///optuna_bead.db",
                         help="Optuna storage URL (sqlite for persistence)")
    args = parser.parse_args()

    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction="maximize",
        load_if_exists=True,
    )

    objective = make_objective(args.image, args.timesteps_per_trial, args.n_envs)
    study.optimize(objective, n_trials=args.trials)

    print("\nBest trial:")
    print(f"  Coverage: {study.best_trial.value:.4f}")
    print("  Params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")


if __name__ == "__main__":
    main()
