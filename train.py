"""
PPO + GAE Training Pipeline
Complete training loop with logging and checkpointing.
"""

import numpy as np
from typing import List, Tuple
import os
from ppo_agent import PPOAgent
from environment import BeadEnvironment


class Trainer:
    """Trainer for PPO agent."""
    
    def __init__(self, agent: PPOAgent, env: BeadEnvironment, num_epochs: int = 200,
                 episodes_per_epoch: int = 10, checkpoint_dir: str = "checkpoints"):
        """
        Initialize trainer.
        
        Args:
            agent: PPO agent to train
            env: Environment
            num_epochs: Number of training epochs
            episodes_per_epoch: Episodes per epoch
            checkpoint_dir: Directory for saving checkpoints
        """
        self.agent = agent
        self.env = env
        self.num_epochs = num_epochs
        self.episodes_per_epoch = episodes_per_epoch
        self.checkpoint_dir = checkpoint_dir
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Training metrics
        self.epoch_rewards = []
        self.epoch_coverages = []
        self.best_reward = -float('inf')
        self.best_coverage = 0.0
    
    def train_episode(self) -> Tuple[float, float, List[np.ndarray], List[int], 
                                     List[float], List[float], List[bool]]:
        """
        Train for one episode.
        
        Returns:
            total_reward: Sum of rewards for episode
            coverage: Path coverage achieved
            states: Collected states
            actions: Collected actions
            rewards: Collected rewards
            values: Collected values
            dones: Terminal flags
        """
        obs, _ = self.env.reset()
        done = False
        truncated = False
        
        states = []
        actions = []
        rewards = []
        values = []
        dones = []
        
        total_reward = 0.0
        
        while not done and not truncated:
            # Policy inference
            action, probs = self.agent.select_action(obs, explore=True)
            value = self.agent.get_value(obs)
            
            # Environment step
            next_obs, reward, done, truncated, info = self.env.step(action)
            
            # Store trajectory
            states.append(obs.copy())
            actions.append(action)
            rewards.append(reward)
            values.append(value)
            dones.append(done or truncated)
            
            total_reward += reward
            obs = next_obs
        
        coverage = info['coverage']
        
        return total_reward, coverage, states, actions, rewards, values, dones
    
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train for one epoch (multiple episodes).
        
        Returns:
            avg_reward: Average reward across episodes
            avg_coverage: Average coverage across episodes
        """
        epoch_rewards = []
        epoch_coverages = []
        
        for _ in range(self.episodes_per_epoch):
            total_reward, coverage, states, actions, rewards, values, dones = \
                self.train_episode()
            
            # Compute GAE
            advantages, returns = self.agent.compute_gae(rewards, values, dones)
            
            # Update networks
            self.agent.train_step(states, actions, advantages, returns)
            
            epoch_rewards.append(total_reward)
            epoch_coverages.append(coverage)
        
        avg_reward = np.mean(epoch_rewards)
        avg_coverage = np.mean(epoch_coverages)
        
        return avg_reward, avg_coverage
    
    def train(self, save_best: bool = True, verbose: bool = True) -> Tuple[List[float], List[float]]:
        """
        Run full training loop.
        
        Args:
            save_best: Whether to save best model
            verbose: Whether to print progress
            
        Returns:
            epoch_rewards: Average reward per epoch
            epoch_coverages: Average coverage per epoch
        """
        for epoch in range(self.num_epochs):
            avg_reward, avg_coverage = self.train_epoch()
            
            self.epoch_rewards.append(avg_reward)
            self.epoch_coverages.append(avg_coverage)
            
            # Track best model
            if save_best and avg_reward > self.best_reward:
                self.best_reward = avg_reward
                self.save_checkpoint(f"best_reward.npz")
            
            if save_best and avg_coverage > self.best_coverage:
                self.best_coverage = avg_coverage
                self.save_checkpoint(f"best_coverage.npz")
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.num_epochs} | "
                      f"Reward: {avg_reward:.2f} | Coverage: {avg_coverage:.2%} | "
                      f"Best Reward: {self.best_reward:.2f}")
        
        if verbose:
            print("\nTraining completed!")
            print(f"Best Reward: {self.best_reward:.2f}")
            print(f"Best Coverage: {self.best_coverage:.2%}")
        
        return self.epoch_rewards, self.epoch_coverages
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        filepath = os.path.join(self.checkpoint_dir, filename)
        self.agent.save(filepath)
    
    def plot_metrics(self, output_file: str = "training_metrics.png"):
        """Plot training metrics (requires matplotlib)."""
        try:
            import matplotlib.pyplot as plt
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Plot rewards
            ax1.plot(self.epoch_rewards, label='Avg Reward', linewidth=2)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Reward')
            ax1.set_title('Training Reward Progress')
            ax1.grid(True)
            ax1.legend()
            
            # Plot coverage
            ax2.plot(self.epoch_coverages, label='Avg Coverage', linewidth=2)
            ax2.axhline(y=0.80, color='r', linestyle='--', label='Target (80%)')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Coverage')
            ax2.set_title('Training Coverage Progress')
            ax2.grid(True)
            ax2.legend()
            
            plt.tight_layout()
            plt.savefig(output_file, dpi=150)
            print(f"Metrics saved to {output_file}")
        except ImportError:
            print("matplotlib not available for plotting")


def train_ppo_agent(image_path: str = None, num_epochs: int = 200, 
                    episodes_per_epoch: int = 10, output_model: str = "ppo_agent.npz"):
    """
    Complete training pipeline.
    
    Args:
        image_path: Path to image for contour extraction
        num_epochs: Number of training epochs
        episodes_per_epoch: Episodes per epoch
        output_model: Output model filename
    """
    print("Initializing PPO + GAE agent...")
    agent = PPOAgent(obs_dim=6, action_dim=5, hidden_dim=256, 
                     learning_rate=1e-3, gamma=0.99, gae_lambda=0.95)
    
    print("Creating environment...")
    env = BeadEnvironment(image_path=image_path)
    
    print("Starting training...")
    trainer = Trainer(agent, env, num_epochs=num_epochs, 
                      episodes_per_epoch=episodes_per_epoch)
    
    rewards, coverages = trainer.train(save_best=True, verbose=True)
    
    # Save final model
    print(f"\nSaving model to {output_model}...")
    agent.save(output_model)
    
    # Plot metrics
    trainer.plot_metrics()
    
    return agent, trainer


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("PPO + GAE Bead Tracing Agent Training")
    print("=" * 60)
    
    # Train without image (default circular path)
    agent, trainer = train_ppo_agent(
        image_path=None,
        num_epochs=500,
        episodes_per_epoch=10,
        output_model="ppo_agent.npz"
    )
    
    print("\nTraining summary:")
    print(f"Final Average Reward: {trainer.epoch_rewards[-1]:.2f}")
    print(f"Final Average Coverage: {trainer.epoch_coverages[-1]:.2%}")
    print(f"Best Reward: {trainer.best_reward:.2f}")
    print(f"Best Coverage: {trainer.best_coverage:.2%}")
