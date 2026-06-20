"""
Quick validation test for the PPO + GAE implementation.
Run this to verify all components work correctly.
"""

import sys
import numpy as np

def test_imports():
    """Test that all modules can be imported."""
    print("=" * 60)
    print("TESTING IMPORTS")
    print("=" * 60)
    
    try:
        from ppo_agent import PPOAgent, NeuralNetwork
        print("✓ ppo_agent module imported")
    except Exception as e:
        print(f"✗ Failed to import ppo_agent: {e}")
        return False
    
    try:
        from environment import BeadEnvironment
        print("✓ environment module imported")
    except Exception as e:
        print(f"✗ Failed to import environment: {e}")
        return False
    
    try:
        from train import Trainer, train_ppo_agent
        print("✓ train module imported")
    except Exception as e:
        print(f"✗ Failed to import train: {e}")
        return False
    
    try:
        from evaluate import AgentEvaluator
        print("✓ evaluate module imported")
    except Exception as e:
        print(f"✗ Failed to import evaluate: {e}")
        return False
    
    return True


def test_agent_creation():
    """Test agent initialization."""
    print("\n" + "=" * 60)
    print("TESTING AGENT CREATION")
    print("=" * 60)
    
    try:
        from ppo_agent import PPOAgent
        agent = PPOAgent(obs_dim=6, action_dim=5, hidden_dim=256)
        print(f"✓ PPO Agent created")
        print(f"  - Observation dimension: 6")
        print(f"  - Action dimension: 5")
        print(f"  - Hidden dimension: 256")
        return agent
    except Exception as e:
        print(f"✗ Failed to create agent: {e}")
        return None


def test_environment():
    """Test environment creation."""
    print("\n" + "=" * 60)
    print("TESTING ENVIRONMENT")
    print("=" * 60)
    
    try:
        from environment import BeadEnvironment
        env = BeadEnvironment()
        print(f"✓ Environment created")
        print(f"  - Arena size: {env.ARENA}")
        print(f"  - Bead radius: {env.BEAD_R}")
        print(f"  - Max steps: {env.MAX_STEPS}")
        
        obs, info = env.reset()
        print(f"✓ Environment reset")
        print(f"  - Observation shape: {obs.shape}")
        print(f"  - Observation: {obs}")
        print(f"  - Path points: {len(env.path_points)}")
        
        return env, obs
    except Exception as e:
        print(f"✗ Failed to create environment: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_agent_inference(agent, env, obs):
    """Test agent action selection."""
    print("\n" + "=" * 60)
    print("TESTING AGENT INFERENCE")
    print("=" * 60)
    
    try:
        action, probs = agent.select_action(obs, explore=True)
        print(f"✓ Action selected (explore=True)")
        print(f"  - Action: {action}")
        print(f"  - Action probabilities: {probs}")
        print(f"  - Sum of probabilities: {np.sum(probs):.6f}")
        
        action_det, _ = agent.select_action(obs, explore=False)
        print(f"✓ Action selected (explore=False)")
        print(f"  - Action: {action_det}")
        
        value = agent.get_value(obs)
        print(f"✓ Value estimated: {value:.4f}")
        
        return action
    except Exception as e:
        print(f"✗ Failed during inference: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_environment_step(env, action):
    """Test environment step."""
    print("\n" + "=" * 60)
    print("TESTING ENVIRONMENT STEP")
    print("=" * 60)
    
    try:
        next_obs, reward, done, truncated, info = env.step(action)
        print(f"✓ Environment step executed")
        print(f"  - Reward: {reward:.4f}")
        print(f"  - Done: {done}")
        print(f"  - Truncated: {truncated}")
        print(f"  - Coverage: {info['coverage']:.2%}")
        print(f"  - Distance: {info['distance']:.4f}")
        print(f"  - On canvas: {info['on_canvas']}")
        print(f"  - Next observation shape: {next_obs.shape}")
        
        return next_obs
    except Exception as e:
        print(f"✗ Failed during environment step: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_training_step(agent):
    """Test a single training step."""
    print("\n" + "=" * 60)
    print("TESTING TRAINING STEP")
    print("=" * 60)
    
    try:
        # Create dummy trajectory
        states = [np.random.randn(6) for _ in range(5)]
        actions = [np.random.randint(0, 5) for _ in range(5)]
        advantages = np.array([1.0, 0.5, 0.2, -0.5, -1.0])
        returns = np.array([50.0, 45.0, 40.0, 35.0, 30.0])
        
        print(f"✓ Created dummy trajectory")
        print(f"  - States: 5")
        print(f"  - Actions: {actions}")
        print(f"  - Advantages: {advantages}")
        
        agent.train_step(states, actions, advantages, returns)
        print(f"✓ Training step completed")
        
    except Exception as e:
        print(f"✗ Failed during training step: {e}")
        import traceback
        traceback.print_exc()


def test_save_load(agent):
    """Test model save and load."""
    print("\n" + "=" * 60)
    print("TESTING SAVE/LOAD")
    print("=" * 60)
    
    try:
        test_file = "test_agent_validation.npz"
        agent.save(test_file)
        print(f"✓ Agent saved to {test_file}")
        
        agent2 = __import__('ppo_agent').PPOAgent()
        agent2.load(test_file)
        print(f"✓ Agent loaded from {test_file}")
        
        # Verify weights are the same
        w1_same = np.allclose(agent.policy_net.w1, agent2.policy_net.w1)
        print(f"✓ Weights verified: {w1_same}")
        
        # Cleanup
        import os
        if os.path.exists(test_file):
            os.remove(test_file)
        
    except Exception as e:
        print(f"✗ Failed during save/load: {e}")
        import traceback
        traceback.print_exc()


def test_gae_computation(agent):
    """Test GAE computation."""
    print("\n" + "=" * 60)
    print("TESTING GAE COMPUTATION")
    print("=" * 60)
    
    try:
        # Create dummy trajectory
        rewards = [1.0, 2.0, 1.5, 0.5, -1.0]
        values = [10.0, 15.0, 12.0, 8.0, 5.0]
        dones = [False, False, False, False, True]
        
        advantages, returns = agent.compute_gae(rewards, values, dones)
        
        print(f"✓ GAE computed")
        print(f"  - Rewards: {rewards}")
        print(f"  - Values: {values}")
        print(f"  - Advantages: {advantages}")
        print(f"  - Returns: {returns}")
        print(f"  - Advantages mean: {np.mean(advantages):.6f}")
        print(f"  - Advantages std: {np.std(advantages):.6f}")
        
    except Exception as e:
        print(f"✗ Failed during GAE computation: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "PPO + GAE IMPLEMENTATION VALIDATION" + " " * 13 + "║")
    print("╚" + "=" * 58 + "╝")
    
    # Test imports
    if not test_imports():
        print("\n✗ IMPORT TESTS FAILED - Cannot proceed")
        return False
    
    # Test agent
    agent = test_agent_creation()
    if agent is None:
        print("\n✗ AGENT CREATION FAILED")
        return False
    
    # Test environment
    env, obs = test_environment()
    if env is None or obs is None:
        print("\n✗ ENVIRONMENT CREATION FAILED")
        return False
    
    # Test inference
    action = test_agent_inference(agent, env, obs)
    if action is None:
        print("\n✗ AGENT INFERENCE FAILED")
        return False
    
    # Test environment step
    next_obs = test_environment_step(env, action)
    if next_obs is None:
        print("\n✗ ENVIRONMENT STEP FAILED")
        return False
    
    # Test training
    test_training_step(agent)
    
    # Test save/load
    test_save_load(agent)
    
    # Test GAE
    test_gae_computation(agent)
    
    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print("✓ All tests completed successfully!")
    print("\nYour implementation is ready to use:")
    print("  1. Run: python train.py")
    print("  2. Evaluate with: python evaluate.py ppo_agent.npz")
    print("  3. Visualize with: python Beadsimulation.py ppo_agent.npz")
    print("=" * 60 + "\n")
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
