"""
Evaluate a trained SB3 PPO model on the BeadTraceEnv.

Usage:
    python evaluate_sb3.py --model ppo_sb3_model.zip --image path1.jpeg --episodes 10
"""
from __future__ import annotations

import argparse
import numpy as np
from stable_baselines3 import PPO

from bead_gym_env import BeadTraceEnv


def evaluate(model_path: str, image_path: str | None, episodes: int = 10,
              deterministic: bool = True):
    model = PPO.load(model_path)
    env = BeadTraceEnv(image_path=image_path)

    rewards, coverages, lengths, successes = [], [], [], []

    for ep in range(episodes):
        obs, _ = env.reset()
        done = truncated = False
        total_reward = 0.0
        steps = 0

        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

        coverage = info["coverage"]
        success = coverage >= 0.80

        rewards.append(total_reward)
        coverages.append(coverage)
        lengths.append(steps)
        successes.append(success)

        print(f"Episode {ep+1:3d} | reward={total_reward:8.2f} | "
              f"coverage={coverage:6.2%} | steps={steps:4d} | "
              f"{'SUCCESS' if success else 'fail'}")

    print("\n--- Summary ---")
    print(f"Mean reward:   {np.mean(rewards):.2f}")
    print(f"Mean coverage: {np.mean(coverages):.2%}")
    print(f"Mean steps:    {np.mean(lengths):.1f}")
    print(f"Success rate:  {np.mean(successes):.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true",
                         help="Sample actions instead of argmax/deterministic")
    args = parser.parse_args()

    evaluate(args.model, args.image, args.episodes,
             deterministic=not args.stochastic)
