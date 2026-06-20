"""
Unified evaluation script for PPO / SAC / RecurrentPPO models, plus
optional Fréchet/DTW path-aware scoring (item #12).

Usage:
    python evaluate_all.py --algo ppo --model ppo_sb3_model.zip --image path1.jpeg --episodes 20
    python evaluate_all.py --algo sac --model sac_bead_model.zip --image path1.jpeg --episodes 20
    python evaluate_all.py --algo recurrent_ppo --model recurrent_ppo_bead.zip --image path1.jpeg --episodes 20
"""
from __future__ import annotations

import argparse
import numpy as np

from bead_gym_env import BeadTraceEnv
from bead_gym_env_continuous import BeadTraceEnvContinuous
from path_reward import frechet_bonus, dtw_bonus, downsample


def evaluate(algo: str, model_path: str, image_path: str | None,
              episodes: int = 10, deterministic: bool = True,
              compute_path_metrics: bool = False):

    if algo == "ppo":
        from stable_baselines3 import PPO
        model = PPO.load(model_path)
        env = BeadTraceEnv(image_path=image_path)
        recurrent = False
    elif algo == "sac":
        from stable_baselines3 import SAC
        model = SAC.load(model_path)
        env = BeadTraceEnvContinuous(image_path=image_path,
                                      normalize_reward=False)
        recurrent = False
    elif algo == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(model_path)
        env = BeadTraceEnv(image_path=image_path)
        recurrent = True
    else:
        raise ValueError(f"Unknown algo: {algo}")

    rewards, coverages, lengths, successes = [], [], [], []
    frechet_scores, dtw_scores = [], []

    for ep in range(episodes):
        obs, _ = env.reset()
        done = truncated = False
        total_reward = 0.0
        steps = 0
        trajectory = []

        lstm_state = None
        episode_start = np.array([True])

        while not done and not truncated:
            if recurrent:
                action, lstm_state = model.predict(
                    obs, state=lstm_state, episode_start=episode_start,
                    deterministic=deterministic,
                )
                episode_start = np.array([False])
            else:
                action, _ = model.predict(obs, deterministic=deterministic)

            obs, reward, done, truncated, info = env.step(action)
            total_reward += info.get("raw_reward", reward)
            steps += 1
            trajectory.append((env._env.pos_x, env._env.pos_y))

        coverage = info["coverage"]
        success = coverage >= 0.80

        rewards.append(total_reward)
        coverages.append(coverage)
        lengths.append(steps)
        successes.append(success)

        line = (f"Episode {ep+1:3d} | reward={total_reward:8.2f} | "
                f"coverage={coverage:6.2%} | steps={steps:4d} | "
                f"{'SUCCESS' if success else 'fail'}")

        if compute_path_metrics:
            traj = downsample(np.array(trajectory), max_points=200)
            path = downsample(env._env.path_points, max_points=200)
            f_score = frechet_bonus(traj, path)
            d_score = dtw_bonus(traj, path)
            frechet_scores.append(f_score)
            dtw_scores.append(d_score)
            line += f" | frechet={f_score:.3f} | dtw={d_score:.3f}"

        print(line)

    print("\n--- Summary ---")
    print(f"Mean reward:   {np.mean(rewards):.2f}")
    print(f"Mean coverage: {np.mean(coverages):.2%}")
    print(f"Mean steps:    {np.mean(lengths):.1f}")
    print(f"Success rate:  {np.mean(successes):.2%}")
    if compute_path_metrics:
        print(f"Mean Frechet bonus: {np.mean(frechet_scores):.3f}")
        print(f"Mean DTW bonus:     {np.mean(dtw_scores):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "sac", "recurrent_ppo"], required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--path_metrics", action="store_true",
                         help="Compute Frechet/DTW scores (slower)")
    args = parser.parse_args()

    evaluate(args.algo, args.model, args.image, args.episodes,
             deterministic=not args.stochastic,
             compute_path_metrics=args.path_metrics)
