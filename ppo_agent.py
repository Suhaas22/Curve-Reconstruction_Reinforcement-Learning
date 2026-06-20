"""
PPO + GAE Reinforcement Learning Agent
Pure NumPy implementation with no PyTorch/TensorFlow dependencies.
"""

import numpy as np
from typing import Tuple, List


class NeuralNetwork:
    """Base neural network with pure NumPy layers."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, seed: int = 42):
        """Initialize network weights and biases."""
        np.random.seed(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Layer 1: input -> hidden
        self.w1 = np.random.normal(0, 0.01, (input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        
        # Layer 2: hidden -> hidden
        self.w2 = np.random.normal(0, 0.01, (hidden_dim, hidden_dim))
        self.b2 = np.zeros((1, hidden_dim))
        
        # Layer 3: hidden -> output
        self.w3 = np.random.normal(0, 0.01, (hidden_dim, output_dim))
        self.b3 = np.zeros((1, output_dim))
        
        # Momentum for optimizer
        self.momentum = 0.9
        self.m_w1 = np.zeros_like(self.w1)
        self.m_b1 = np.zeros_like(self.b1)
        self.m_w2 = np.zeros_like(self.w2)
        self.m_b2 = np.zeros_like(self.b2)
        self.m_w3 = np.zeros_like(self.w3)
        self.m_b3 = np.zeros_like(self.b3)
    
    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """ReLU activation."""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        """ReLU derivative."""
        return (x > 0).astype(float)
    
    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """Softmax for policy output."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple]:
        """Forward pass, returning output and intermediate activations."""
        self.x = x
        self.z1 = x @ self.w1 + self.b1
        self.h1 = self.relu(self.z1)
        
        self.z2 = self.h1 @ self.w2 + self.b2
        self.h2 = self.relu(self.z2)
        
        self.z3 = self.h2 @ self.w3 + self.b3
        output = self.z3
        
        return output, (self.h1, self.h2)
    
    def update_weights(self, dw1, db1, dw2, db2, dw3, db3, learning_rate: float):
        """Update weights using SGD with momentum."""
        # Layer 1
        self.m_w1 = self.momentum * self.m_w1 - learning_rate * dw1
        self.m_b1 = self.momentum * self.m_b1 - learning_rate * db1
        self.w1 += self.m_w1
        self.b1 += self.m_b1
        
        # Layer 2
        self.m_w2 = self.momentum * self.m_w2 - learning_rate * dw2
        self.m_b2 = self.momentum * self.m_b2 - learning_rate * db2
        self.w2 += self.m_w2
        self.b2 += self.m_b2
        
        # Layer 3
        self.m_w3 = self.momentum * self.m_w3 - learning_rate * dw3
        self.m_b3 = self.momentum * self.m_b3 - learning_rate * db3
        self.w3 += self.m_w3
        self.b3 += self.m_b3


class PPOAgent:
    """Proximal Policy Optimization Agent with Generalized Advantage Estimation."""
    
    def __init__(self, obs_dim: int = 6, action_dim: int = 5, hidden_dim: int = 256,
                 learning_rate: float = 1e-3, gamma: float = 0.99, gae_lambda: float = 0.95,
                 seed: int = 42):
        """Initialize PPO agent with separate policy and value networks."""
        np.random.seed(seed)
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        
        # Policy network (actor)
        self.policy_net = NeuralNetwork(obs_dim, hidden_dim, action_dim, seed)
        
        # Value network (critic)
        self.value_net = NeuralNetwork(obs_dim, hidden_dim, 1, seed + 1)
    
    def select_action(self, observation: np.ndarray, explore: bool = True) -> Tuple[int, np.ndarray]:
        """
        Select action from policy distribution.
        
        Args:
            observation: State vector (6D)
            explore: Whether to sample from distribution or take argmax
            
        Returns:
            action: Selected action index
            probs: Action probabilities
        """
        obs_reshaped = observation.reshape(1, -1)
        logits, _ = self.policy_net.forward(obs_reshaped)
        probs = self.policy_net.softmax(logits)
        
        if explore:
            action = np.random.choice(self.action_dim, p=probs[0])
        else:
            action = np.argmax(probs[0])
        
        return action, probs[0]
    
    def get_value(self, observation: np.ndarray) -> float:
        """
        Estimate value of state.
        
        Args:
            observation: State vector (6D)
            
        Returns:
            value: Scalar value estimate
        """
        obs_reshaped = observation.reshape(1, -1)
        value, _ = self.value_net.forward(obs_reshaped)
        return value[0, 0]
    
    def compute_gae(self, rewards: List[float], values: List[float], 
                    dones: List[bool]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation.
        
        Args:
            rewards: Episode rewards
            values: State value estimates
            dones: Episode termination flags
            
        Returns:
            advantages: Normalized advantage estimates
            returns: Discounted returns
        """
        advantages = []
        gae = 0.0
        
        # Backward pass through trajectory
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_value = 0.0
            else:
                next_non_terminal = 1.0 - dones[t]
                next_value = values[t + 1]
            
            # Temporal difference error
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            
            # Exponential moving average
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        
        # Normalize advantages for stability
        if len(advantages) > 1:
            adv_mean = np.mean(advantages)
            adv_std = np.std(advantages)
            if adv_std > 0:
                advantages = (advantages - adv_mean) / (adv_std + 1e-8)
        
        returns = advantages + np.array(values)
        
        return advantages, returns
    
    def train_step(self, states: List[np.ndarray], actions: List[int], 
                   advantages: np.ndarray, returns: np.ndarray):
        """
        Perform one training step on collected trajectory.
        
        Args:
            states: List of observations
            actions: List of actions taken
            advantages: Computed advantages
            returns: Discounted returns
        """
        states = np.array(states)
        actions = np.array(actions)
        
        # Policy network forward pass
        logits, (h1_policy, h2_policy) = self.policy_net.forward(states)
        probs = self.policy_net.softmax(logits)
        
        # Value network forward pass
        v_pred, (h1_value, h2_value) = self.value_net.forward(states)
        v_pred = v_pred.squeeze()
        
        # Policy gradient: ∇π = ∇log π(a|s) * A
        batch_size = len(states)
        for i in range(batch_size):
            action_idx = actions[i]
            adv = advantages[i]
            
            # Gradient of log softmax w.r.t. logits
            grad_logits = probs[i].copy()
            grad_logits[action_idx] -= 1.0
            grad_logits *= adv / max(1.0, batch_size)
            
            # Backprop through policy network
            grad_z3 = grad_logits.reshape(1, -1)
            grad_w3 = h2_policy[i:i+1].T @ grad_z3
            grad_b3 = grad_z3
            
            grad_h2 = grad_z3 @ self.policy_net.w3.T
            grad_z2 = grad_h2 * self.policy_net.relu_derivative(self.policy_net.z2[i:i+1])
            grad_w2 = h1_policy[i:i+1].T @ grad_z2
            grad_b2 = grad_z2
            
            grad_h1 = grad_z2 @ self.policy_net.w2.T
            grad_z1 = grad_h1 * self.policy_net.relu_derivative(self.policy_net.z1[i:i+1])
            grad_w1 = self.policy_net.x[i:i+1].T @ grad_z1
            grad_b1 = grad_z1
            
            self.policy_net.update_weights(
                grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3,
                self.learning_rate
            )
        
        # Value function update: MSE loss
        for i in range(batch_size):
            v_loss = returns[i] - v_pred[i]
            
            # Backprop through value network
            grad_output = -2 * v_loss / max(1.0, batch_size)
            grad_z3 = np.array([[grad_output]])
            grad_w3 = h2_value[i:i+1].T @ grad_z3
            grad_b3 = grad_z3
            
            grad_h2 = grad_z3 @ self.value_net.w3.T
            grad_z2 = grad_h2 * self.value_net.relu_derivative(self.value_net.z2[i:i+1])
            grad_w2 = h1_value[i:i+1].T @ grad_z2
            grad_b2 = grad_z2
            
            grad_h1 = grad_z2 @ self.value_net.w2.T
            grad_z1 = grad_h1 * self.value_net.relu_derivative(self.value_net.z1[i:i+1])
            grad_w1 = self.value_net.x[i:i+1].T @ grad_z1
            grad_b1 = grad_z1
            
            self.value_net.update_weights(
                grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3,
                self.learning_rate
            )
    
    def save(self, filepath: str):
        """Save agent weights to NPZ file."""
        np.savez(
            filepath,
            policy_w1=self.policy_net.w1,
            policy_b1=self.policy_net.b1,
            policy_w2=self.policy_net.w2,
            policy_b2=self.policy_net.b2,
            policy_w3=self.policy_net.w3,
            policy_b3=self.policy_net.b3,
            value_w1=self.value_net.w1,
            value_b1=self.value_net.b1,
            value_w2=self.value_net.w2,
            value_b2=self.value_net.b2,
            value_w3=self.value_net.w3,
            value_b3=self.value_net.b3,
        )
    
    def load(self, filepath: str):
        """Load agent weights from NPZ file."""
        data = np.load(filepath)
        self.policy_net.w1 = data['policy_w1']
        self.policy_net.b1 = data['policy_b1']
        self.policy_net.w2 = data['policy_w2']
        self.policy_net.b2 = data['policy_b2']
        self.policy_net.w3 = data['policy_w3']
        self.policy_net.b3 = data['policy_b3']
        
        self.value_net.w1 = data['value_w1']
        self.value_net.b1 = data['value_b1']
        self.value_net.w2 = data['value_w2']
        self.value_net.b2 = data['value_b2']
        self.value_net.w3 = data['value_w3']
        self.value_net.b3 = data['value_b3']
