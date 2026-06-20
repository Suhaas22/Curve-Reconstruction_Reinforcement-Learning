"""
Phase 2 Tier-1 Upgrade: Soft Actor-Critic (SAC) with continuous action space
==============================================================================

Implements:
  3. Continuous 2D action space (ax, ay) in [-1,1]^2 via SAC
  7. Reward normalisation (RunningMeanStd) + potential-based shaping
  10. Parallel vectorised environments

SAC has built-in entropy maximisation (auto entropy tuning by default),
so item #2 (entropy annealing) is naturally subsumed for this algorithm.

Usage:
    python train_sac.py --image path1.jpeg --timesteps 1000000 --n_envs 8
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from bead_gym_env_continuous import BeadTraceEnvContinuous, OBS_DIM


def build_env_fn(image_path, seed, normalize_reward, reward_shaping):
    def _init():
        env = BeadTraceEnvContinuous(
            image_path=image_path, seed=seed,
            normalize_reward=normalize_reward,
            reward_shaping=reward_shaping,
        )
        return Monitor(env)
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--buffer_size", type=int, default=1_000_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--no_reward_norm", action="store_true")
    parser.add_argument("--no_shaping", action="store_true")
    parser.add_argument("--out", type=str, default="sac_bead_model")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_sac")
    parser.add_argument("--use_subproc", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    vec_cls = SubprocVecEnv if args.use_subproc else DummyVecEnv
    env_fns = [
        build_env_fn(args.image, seed=200 + i,
                      normalize_reward=not args.no_reward_norm,
                      reward_shaping=not args.no_shaping)
        for i in range(args.n_envs)
    ]
    vec_env = vec_cls(env_fns)

    print(f"Observation dim: {OBS_DIM}")
    print(f"Action space: continuous 2D in [-1, 1]")
    print(f"Parallel envs: {args.n_envs}")

    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=args.lr,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",          # built-in entropy maximisation
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], qf=[256, 256])),
        verbose=1,
        tensorboard_log="./tb_logs",
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000 // max(args.n_envs, 1), 1000),
        save_path=args.checkpoint_dir,
        name_prefix="sac_bead",
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_cb,
        progress_bar=True,
    )

    model.save(args.out)
    print(f"\nSaved final model to {args.out}.zip")


if __name__ == "__main__":
    main()
