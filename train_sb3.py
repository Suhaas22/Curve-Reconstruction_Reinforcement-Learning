"""
Phase 1 Tier-1 Upgrade: PyTorch + Stable-Baselines3 PPO
=========================================================

Implements, in one script:
  1. Full PPO with clipped surrogate objective (SB3 default, eps=0.2)
  2. Entropy annealing (beta: 0.01 -> 0.001) via EntropyAnnealCallback
  4. Expanded 12-16D observation space (BeadTraceEnv, 14D by default)
  5. Mini-batch epochs with replay (n_steps=2048, n_epochs=10, batch=256)
  6. PyTorch actor-critic with Adam (lr=3e-4), grad clip 0.5,
     orthogonal init (SB3 defaults already do this)
  10. Parallel vectorised environments (n_envs configurable)

Usage:
    pip install torch stable-baselines3 gymnasium sb3-contrib

    python train_sb3.py --image path1.jpeg --timesteps 2_000_000 --n_envs 8
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from bead_gym_env import BeadTraceEnv, OBS_DIM
from callbacks import EntropyAnnealCallback


def build_env_fn(image_path, seed):
    def _init():
        env = BeadTraceEnv(image_path=image_path, seed=seed)
        return Monitor(env)
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None,
                         help="Path to image for contour tracing "
                              "(omit for default circular path)")
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--rollout_len", type=int, default=2048,
                         help="n_steps per env per update")
    parser.add_argument("--n_epochs", type=int, default=10,
                         help="PPO mini-batch epochs per update")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--ent_start", type=float, default=0.01)
    parser.add_argument("--ent_final", type=float, default=0.001)
    parser.add_argument("--out", type=str, default="ppo_sb3_model")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_sb3")
    parser.add_argument("--use_subproc", action="store_true",
                         help="Use SubprocVecEnv (true multiprocessing) "
                              "instead of DummyVecEnv")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    vec_cls = SubprocVecEnv if args.use_subproc else DummyVecEnv
    env_fns = [build_env_fn(args.image, seed=100 + i) for i in range(args.n_envs)]
    vec_env = vec_cls(env_fns)

    print(f"Observation dim: {OBS_DIM}")
    print(f"Parallel envs: {args.n_envs} ({'SubprocVecEnv' if args.use_subproc else 'DummyVecEnv'})")

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=args.lr,
        n_steps=args.rollout_len,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=args.clip_range,       # PPO clip ratio eps=0.2 (item 1)
        ent_coef=args.ent_start,          # starting entropy beta (item 2)
        vf_coef=0.5,
        max_grad_norm=0.5,                # gradient clipping (item 6)
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            ortho_init=True,              # orthogonal init (item 6)
        ),
        verbose=1,
        tensorboard_log="./tb_logs",
    )

    entropy_cb = EntropyAnnealCallback(
        beta_start=args.ent_start,
        beta_final=args.ent_final,
        total_timesteps=args.timesteps,
        verbose=1,
    )
    checkpoint_cb = CheckpointCallback(
        save_freq=max(args.rollout_len * 5, 10_000) // max(args.n_envs, 1),
        save_path=args.checkpoint_dir,
        name_prefix="ppo_bead",
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList([entropy_cb, checkpoint_cb]),
        progress_bar=True,
    )

    model.save(args.out)
    print(f"\nSaved final model to {args.out}.zip")


if __name__ == "__main__":
    main()
