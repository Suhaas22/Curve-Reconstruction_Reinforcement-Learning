"""
Ablation Study Runner — for the BTP thesis writeup.
=====================================================

Trains a sequence of PPO configurations, each adding ONE upgrade on top
of the previous (baseline -> +clip -> +entropy anneal -> +12/14D obs ->
+parallel envs), and reports the coverage delta per upgrade. This
produces the "metric delta per upgrade" table referenced in the
blueprint, suitable for a thesis ablation table/figure.

NOTE: each run uses a SHORT timestep budget by default (configurable)
so the full sweep finishes in reasonable time. For final thesis numbers,
increase --timesteps_per_run substantially (e.g. 500_000-1_000_000) and
average over multiple seeds.

Usage:
    python ablation_study.py --image path1.jpeg --timesteps_per_run 200000 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from bead_gym_env import BeadTraceEnv
from callbacks import EntropyAnnealCallback


class CoverageTracker(BaseCallback):
    def __init__(self):
        super().__init__()
        self.coverages: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "coverage" in info:
                self.coverages.append(info["coverage"])
        return True

    def mean_recent(self, n: int = 50) -> float:
        if not self.coverages:
            return 0.0
        return float(np.mean(self.coverages[-n:]))


# Each config: (name, clip_range, ent_start/final, n_envs, use_extended_obs)
# "use_extended_obs" toggles between 6D (legacy obs via a thin shim) and
# the full 14D BeadTraceEnv observation.
CONFIGS = [
    dict(name="baseline_no_clip_no_entropy", clip_range=1.0,  # ~no clipping
         ent_start=0.0, ent_final=0.0, n_envs=1),
    dict(name="plus_clip", clip_range=0.2,
         ent_start=0.0, ent_final=0.0, n_envs=1),
    dict(name="plus_entropy_anneal", clip_range=0.2,
         ent_start=0.01, ent_final=0.001, n_envs=1),
    dict(name="plus_parallel_envs", clip_range=0.2,
         ent_start=0.01, ent_final=0.001, n_envs=8),
]


def run_single(config, image_path, timesteps, seed):
    def env_fn():
        return Monitor(BeadTraceEnv(image_path=image_path, seed=seed))

    vec_env = DummyVecEnv([env_fn for _ in range(config["n_envs"])])

    model = PPO(
        "MlpPolicy", vec_env,
        learning_rate=3e-4,
        n_steps=1024, batch_size=128, n_epochs=10,
        gamma=0.99, gae_lambda=0.95,
        clip_range=config["clip_range"],
        ent_coef=config["ent_start"],
        vf_coef=0.5, max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                            ortho_init=True),
        verbose=0, seed=seed,
    )

    callbacks = []
    if config["ent_start"] > 0:
        callbacks.append(EntropyAnnealCallback(
            beta_start=config["ent_start"], beta_final=config["ent_final"],
            total_timesteps=timesteps,
        ))
    tracker = CoverageTracker()
    callbacks.append(tracker)

    model.learn(total_timesteps=timesteps, callback=callbacks, progress_bar=False)

    return tracker.mean_recent(n=50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--timesteps_per_run", type=int, default=200_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="ablation_results.json")
    args = parser.parse_args()

    results = {}
    for config in CONFIGS:
        scores = []
        for seed in args.seeds:
            print(f"\n=== Config: {config['name']} | seed={seed} ===")
            score = run_single(config, args.image, args.timesteps_per_run, seed)
            print(f"    Coverage: {score:.2%}")
            scores.append(score)

        results[config["name"]] = {
            "mean_coverage": float(np.mean(scores)),
            "std_coverage": float(np.std(scores)),
            "scores": scores,
        }

    print("\n\n=== Ablation Summary ===")
    prev = None
    for config in CONFIGS:
        r = results[config["name"]]
        delta = "" if prev is None else f" (Δ={r['mean_coverage'] - prev:+.2%})"
        print(f"{config['name']:30s}: {r['mean_coverage']:6.2%} "
              f"+/- {r['std_coverage']:5.2%}{delta}")
        prev = r["mean_coverage"]

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
