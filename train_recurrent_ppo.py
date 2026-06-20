"""
Phase 3 Tier-1 Upgrade: RecurrentPPO (LSTM policy) + Curriculum Learning
==========================================================================

Implements:
  8. Curriculum learning (Stage 1-4, auto-advance on coverage)
  9. LSTM recurrent policy via sb3-contrib RecurrentPPO
  12. (optional) Fréchet/DTW path-aware terminal bonus for evaluation

Requires:
    pip install sb3-contrib

Usage:
    # Single-process (required for curriculum hot-swapping)
    python train_recurrent_ppo.py --timesteps 2000000 --n_envs 4 --curriculum

    # Fixed image, no curriculum
    python train_recurrent_ppo.py --image path1.jpeg --timesteps 2000000 --n_envs 8
"""
from __future__ import annotations

import argparse
import os

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from bead_gym_env import BeadTraceEnv, OBS_DIM
from callbacks import EntropyAnnealCallback
from curriculum import CurriculumVecEnvWrapper, DEFAULT_CURRICULUM


def build_env_fn(image_path, seed):
    def _init():
        env = BeadTraceEnv(image_path=image_path, seed=seed)
        return Monitor(env)
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None,
                         help="Fixed image (ignored if --curriculum is set)")
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n_envs", type=int, default=4)
    parser.add_argument("--rollout_len", type=int, default=2048)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--ent_start", type=float, default=0.01)
    parser.add_argument("--ent_final", type=float, default=0.001)
    parser.add_argument("--lstm_hidden", type=int, default=256)
    parser.add_argument("--curriculum", action="store_true",
                         help="Enable Stage 1-4 curriculum (requires "
                              "single-process DummyVecEnv)")
    parser.add_argument("--coverage_threshold", type=float, default=0.8)
    parser.add_argument("--out", type=str, default="recurrent_ppo_bead")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_recurrent")
    parser.add_argument("--use_subproc", action="store_true",
                         help="Ignored if --curriculum is set")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    initial_image = DEFAULT_CURRICULUM[0] if args.curriculum else args.image
    env_fns = [build_env_fn(initial_image, seed=300 + i) for i in range(args.n_envs)]

    if args.curriculum:
        vec_env = DummyVecEnv(env_fns)
        vec_env = CurriculumVecEnvWrapper(
            vec_env, curriculum=DEFAULT_CURRICULUM,
            coverage_threshold=args.coverage_threshold,
        )
        print(f"Curriculum enabled: {DEFAULT_CURRICULUM}")
    else:
        vec_cls = SubprocVecEnv if args.use_subproc else DummyVecEnv
        vec_env = vec_cls(env_fns)

    print(f"Observation dim: {OBS_DIM}")
    print(f"LSTM hidden size: {args.lstm_hidden}")
    print(f"Parallel envs: {args.n_envs}")

    model = RecurrentPPO(
        policy="MlpLstmPolicy",
        env=vec_env,
        learning_rate=args.lr,
        n_steps=args.rollout_len,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=args.clip_range,
        ent_coef=args.ent_start,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            lstm_hidden_size=args.lstm_hidden,
            ortho_init=True,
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
        name_prefix="recurrent_ppo_bead",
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
