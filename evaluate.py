"""
Evaluation utilities for trained agent.
"""

import numpy as np
from ppo_agent import PPOAgent
from environment import BeadEnvironment


class AgentEvaluator:
    """Evaluate trained agent performance."""
    
    def __init__(self, agent: PPOAgent, env: BeadEnvironment):
        """
        Initialize evaluator.
        
        Args:
            agent: Trained PPO agent
            env: Evaluation environment
        """
        self.agent = agent
        self.env = env
    
    def evaluate_episode(self, render: bool = False) -> dict[str, object]:
        """
        Evaluate single episode.
        
        Returns:
            metrics: Dictionary of performance metrics
        """
        obs, _ = self.env.reset()
        done = False
        truncated = False
        
        total_reward = 0.0
        step_count = 0
        trajectory = []
        
        while not done and not truncated:
            # Select action (deterministic)
            action, _ = self.agent.select_action(obs, explore=False)
            
            # Step environment
            next_obs, reward, done, truncated, info = self.env.step(action)
            
            total_reward += reward
            step_count += 1
            
            trajectory.append({
                'pos_x': self.env.pos_x,
                'pos_y': self.env.pos_y,
                'action': action,
                'reward': reward,
                'distance': obs[4],
                'coverage': info['coverage'],
            })
            
            obs = next_obs
        
        coverage = len(self.env.covered_points) / max(1, len(self.env.path_points))
        success = coverage >= 0.80
        
        metrics = {
            'total_reward': total_reward,
            'steps': step_count,
            'coverage': coverage,
            'success': success,
            'trajectory': trajectory,
            'avg_distance': np.mean([t['distance'] for t in trajectory]),
            'final_distance': trajectory[-1]['distance'] if trajectory else 0.0,
        }
        
        return metrics
    
    def evaluate_multiple(self, num_episodes: int = 5, verbose: bool = True) -> dict[str, object]:
        """
        Evaluate multiple episodes.
        
        Args:
            num_episodes: Number of evaluation episodes
            verbose: Whether to print progress
            
        Returns:
            summary: Summary statistics across episodes
        """
        all_metrics = []
        
        for i in range(num_episodes):
            metrics = self.evaluate_episode()
            all_metrics.append(metrics)
            
            if verbose:
                print(f"Episode {i + 1}/{num_episodes} | "
                      f"Reward: {metrics['total_reward']:.2f} | "
                      f"Coverage: {metrics['coverage']:.2%} | "
                      f"Success: {metrics['success']}")
        
        # Aggregate metrics
        rewards = [m['total_reward'] for m in all_metrics]
        coverages = [m['coverage'] for m in all_metrics]
        successes = [m['success'] for m in all_metrics]
        steps = [m['steps'] for m in all_metrics]
        
        summary = {
            'num_episodes': num_episodes,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'mean_coverage': np.mean(coverages),
            'std_coverage': np.std(coverages),
            'min_coverage': np.min(coverages),
            'max_coverage': np.max(coverages),
            'success_rate': np.mean(successes),
            'mean_steps': np.mean(steps),
            'std_steps': np.std(steps),
            'all_metrics': all_metrics,
        }
        
        return summary
    
    def print_summary(self, summary: dict[str, object]) -> None:
        """Print evaluation summary."""
        print("\n" + "=" * 70)
        print("EVALUATION SUMMARY")
        print("=" * 70)
        print(f"\nEpisodes Evaluated: {summary['num_episodes']}")
        print(f"\nReward Statistics:")
        print(f"  Mean:   {summary['mean_reward']:.2f}")
        print(f"  Std:    {summary['std_reward']:.2f}")
        print(f"  Min:    {summary['min_reward']:.2f}")
        print(f"  Max:    {summary['max_reward']:.2f}")
        print(f"\nCoverage Statistics:")
        print(f"  Mean:   {summary['mean_coverage']:.2%}")
        print(f"  Std:    {summary['std_coverage']:.2%}")
        print(f"  Min:    {summary['min_coverage']:.2%}")
        print(f"  Max:    {summary['max_coverage']:.2%}")
        print(f"\nSuccess Rate: {summary['success_rate']:.1%} "
              f"({int(summary['success_rate'] * summary['num_episodes'])}/"
              f"{summary['num_episodes']} episodes)")
        print(f"\nSteps per Episode:")
        print(f"  Mean:   {summary['mean_steps']:.1f}")
        print(f"  Std:    {summary['std_steps']:.1f}")
        print("\n" + "=" * 70)


def evaluate_agent(model_path: str, image_path: str | None = None, 
                   num_episodes: int = 5) -> dict[str, object]:
    """
    Evaluate trained agent.
    
    Args:
        model_path: Path to saved agent model
        image_path: Path to image (optional)
        num_episodes: Number of evaluation episodes
    """
    print("Loading agent...")
    agent = PPOAgent()
    agent.load(model_path)
    
    print("Creating environment...")
    env = BeadEnvironment(image_path=image_path)
    
    print("Evaluating agent...")
    evaluator = AgentEvaluator(agent, env)
    summary = evaluator.evaluate_multiple(num_episodes, verbose=True)
    
    evaluator.print_summary(summary)
    
    return summary


if __name__ == "__main__":
    import sys
    
    model_file = "ppo_agent.npz"
    image_file = None
    num_evals = 5
    
    if len(sys.argv) > 1:
        model_file = sys.argv[1]
    if len(sys.argv) > 2:
        image_file = sys.argv[2]
    if len(sys.argv) > 3:
        num_evals = int(sys.argv[3])
    
    evaluate_agent(model_file, image_file, num_evals)
