"""
Phase 4 Tier-1 Upgrade: Weights & Biases experiment tracking (item #11).

This is a thin wrapper that adds W&B logging to any of the train_*.py
scripts via SB3's built-in WandbCallback (from wandb.integration.sb3).

Usage (drop-in replacement for train_sb3.py's model.learn call):

    pip install wandb
    wandb login   # one-time, paste your API key

    python train_with_wandb.py --algo ppo --image path1.jpeg --timesteps 2000000

Logs: reward, coverage, entropy, value loss, policy loss, clip fraction,
explained variance (all logged automatically by SB3 to its logger, which
WandbCallback mirrors to W&B).
"""
from __future__ import annotations

import argparse
import os

import wandb
from wandb.integration.sb3 import WandbCallback

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from bead_gym_env import BeadTraceEnv, OBS_DIM as OBS_DIM_DISCRETE
from bead_gym_env_continuous import BeadTraceEnvContinuous, OBS_DIM as OBS_DIM_CONT
from callbacks import EntropyAnnealCallback


def build_env_fn_discrete(image_path, seed):
    def _init():
        return Monitor(BeadTraceEnv(image_path=image_path, seed=seed))
    return _init


def build_env_fn_continuous(image_path, seed):
    def _init():
        return Monitor(BeadTraceEnvContinuous(image_path=image_path, seed=seed))
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--project", type=str, default="bead-tracing-btp")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--out", type=str, default="model_with_wandb")
    parser.add_argument("--use_subproc", action="store_true")
    args = parser.parse_args()

    run = wandb.init(
        project=args.project,
        name=args.run_name,
        config=vars(args),
        sync_tensorboard=True,
        monitor_gym=True,
        save_code=True,
    )

    vec_cls = SubprocVecEnv if args.use_subproc else DummyVecEnv

    if args.algo == "ppo":
        env_fns = [build_env_fn_discrete(args.image, 400 + i) for i in range(args.n_envs)]
        vec_env = vec_cls(env_fns)
        print(f"Obs dim: {OBS_DIM_DISCRETE}")

        model = PPO(
            "MlpPolicy", vec_env,
            learning_rate=args.lr,
            n_steps=2048, batch_size=256, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                                ortho_init=True),
            verbose=1, tensorboard_log=f"./tb_logs/{run.id}",
        )
        entropy_cb = EntropyAnnealCallback(
            beta_start=0.01, beta_final=0.001, total_timesteps=args.timesteps,
        )
        extra_cb = [entropy_cb]
    else:
        env_fns = [build_env_fn_continuous(args.image, 500 + i) for i in range(args.n_envs)]
        vec_env = vec_cls(env_fns)
        print(f"Obs dim: {OBS_DIM_CONT}")

        model = SAC(
            "MlpPolicy", vec_env,
            learning_rate=args.lr,
            buffer_size=1_000_000, batch_size=256,
            gamma=0.99, tau=0.005, ent_coef="auto",
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], qf=[256, 256])),
            verbose=1, tensorboard_log=f"./tb_logs/{run.id}",
        )
        extra_cb = []

    wandb_cb = WandbCallback(
        gradient_save_freq=10_000,
        model_save_path=f"wandb_models/{run.id}",
        verbose=2,
    )
    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000 // max(args.n_envs, 1), 1000),
        save_path=f"checkpoints_{args.algo}_wandb",
        name_prefix=f"{args.algo}_bead",
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList(extra_cb + [wandb_cb, checkpoint_cb]),
        progress_bar=True,
    )

    model.save(args.out)
    run.finish()
    print(f"\nSaved final model to {args.out}.zip")


if __name__ == "__main__":
    main()
