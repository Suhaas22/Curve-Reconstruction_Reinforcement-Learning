"""
Continuous-action Gymnasium wrapper around BeadEnvironment for SAC/TD3
(Tier-1 item #3: continuous 2D force vector (ax, ay) in [-1, 1]^2).

Reuses the same physics constants and reward table as environment.py but
drives the bead with a continuous acceleration vector instead of one of
5 discrete directions. Also reuses the expanded 14D observation from
bead_gym_env.py (item #4) and adds reward normalisation (item #7).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from environment import BeadEnvironment
from bead_gym_env import OBS_DIM, USE_12D, _DROP_INDICES


class RunningMeanStd:
    """Tracks running mean/variance for reward normalisation (item #7)."""

    def __init__(self, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x: float):
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.var += (delta * delta2 - self.var) / self.count

    @property
    def std(self) -> float:
        return float(np.sqrt(max(self.var, 1e-8)))


class BeadTraceEnvContinuous(gym.Env):
    """Continuous 2D-force action space + 14D obs + reward normalisation
    and potential-based progress shaping.

    Action: Box([-1, 1]^2) -> (ax, ay) acceleration direction/magnitude.
    """

    metadata = {"render_modes": []}

    # Reward shaping / normalisation
    REWARD_CLIP = 10.0
    SHAPING_SCALE = 5.0  # phi(s) = coverage_ratio * SHAPING_SCALE

    def __init__(self, image_path: str | None = None, seed: int = 42,
                 normalize_reward: bool = True, reward_shaping: bool = True):
        super().__init__()
        self._env = BeadEnvironment(image_path=image_path, seed=seed)
        self._image_path = image_path
        self._seed = seed

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self.normalize_reward = normalize_reward
        self.reward_shaping = reward_shaping
        self._reward_rms = RunningMeanStd()
        self._prev_progress = 0.0

    # ------------------------------------------------------------------
    def _lookahead_point(self, steps: int = 5) -> tuple[float, float]:
        env = self._env
        if len(env.path_points) == 0:
            return 0.0, 0.0
        _, _, _, closest_idx = env._find_closest_path_point()
        if closest_idx < 0:
            return 0.0, 0.0
        target_idx = (closest_idx + steps) % len(env.path_points)
        target = env.path_points[target_idx]
        dx = (target[0] - env.pos_x) / env.ARENA
        dy = (target[1] - env.pos_y) / env.ARENA
        return float(dx), float(dy)

    def _build_observation(self) -> np.ndarray:
        env = self._env
        base = env._get_observation()

        speed = np.sqrt(env.vel_x ** 2 + env.vel_y ** 2)
        speed_norm = speed / max(env.MAX_SPEED, 1e-6)
        heading = np.arctan2(env.vel_y, env.vel_x) / np.pi

        look_dx, look_dy = self._lookahead_point(steps=5)

        total_points = max(1, len(env.path_points))
        progress_ratio = len(env.covered_points) / total_points
        steps_remaining = (env.MAX_STEPS - env.step_count) / env.MAX_STEPS

        full = np.concatenate([
            base,
            np.array([env.vel_x, env.vel_y], dtype=np.float32),
            np.array([speed_norm], dtype=np.float32),
            np.array([heading], dtype=np.float32),
            np.array([look_dx, look_dy], dtype=np.float32),
            np.array([progress_ratio], dtype=np.float32),
            np.array([steps_remaining], dtype=np.float32),
        ]).astype(np.float32)

        if USE_12D:
            mask = np.ones(full.shape[0], dtype=bool)
            mask[_DROP_INDICES] = False
            full = full[mask]

        return full

    # ------------------------------------------------------------------
    def _apply_continuous_action(self, action: np.ndarray):
        """Directly integrate a continuous acceleration, bypassing the
        discrete _update_physics action map but reusing the same physics
        constants (friction, max speed, bounce, boundary)."""
        env = self._env
        ax, ay = float(np.clip(action[0], -1, 1)), float(np.clip(action[1], -1, 1))

        env.hit_boundary = False

        prev_vel_mag = np.sqrt(env.vel_x ** 2 + env.vel_y ** 2)
        if prev_vel_mag > 0 and (ax != 0 or ay != 0):
            curr_dir = np.arctan2(env.vel_y, env.vel_x)
            action_dir = np.arctan2(ay, ax)
            angle_diff = abs(curr_dir - action_dir)
            if angle_diff > 0.1:
                env.vel_x *= env.TURN_DAMP
                env.vel_y *= env.TURN_DAMP

        env.vel_x += ax * env.ACCEL * env.DT
        env.vel_y += ay * env.ACCEL * env.DT

        # Friction proportional to how little force is applied on each axis
        env.vel_x -= env.vel_x * env.FRICTION * env.DT * (1.0 - abs(ax))
        env.vel_y -= env.vel_y * env.FRICTION * env.DT * (1.0 - abs(ay))

        speed = np.sqrt(env.vel_x ** 2 + env.vel_y ** 2)
        if speed > env.MAX_SPEED:
            env.vel_x *= env.MAX_SPEED / speed
            env.vel_y *= env.MAX_SPEED / speed

        env.pos_x += env.vel_x * env.DT
        env.pos_y += env.vel_y * env.DT

        if env.pos_x > env.BOUNDARY:
            env.hit_boundary = True
            env.pos_x = env.BOUNDARY
            env.vel_x = -abs(env.vel_x) * env.BOUNCE
        elif env.pos_x < -env.BOUNDARY:
            env.hit_boundary = True
            env.pos_x = -env.BOUNDARY
            env.vel_x = abs(env.vel_x) * env.BOUNCE

        if env.pos_y > env.BOUNDARY:
            env.hit_boundary = True
            env.pos_y = env.BOUNDARY
            env.vel_y = -abs(env.vel_y) * env.BOUNCE
        elif env.pos_y < -env.BOUNDARY:
            env.hit_boundary = True
            env.pos_y = -env.BOUNDARY
            env.vel_y = abs(env.vel_y) * env.BOUNCE

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self._env.reset()
        self._prev_progress = 0.0
        obs = self._build_observation()
        return obs, {}

    def step(self, action: np.ndarray):
        env = self._env
        self._apply_continuous_action(action)
        env.step_count += 1

        next_obs_base = env._get_observation()
        curr_dist = next_obs_base[4]
        on_canvas = not env.hit_boundary

        # action==4 ("no change") doesn't exist for continuous control;
        # treat near-zero action vector as the analogue for the no-change
        # penalty in _calculate_reward.
        action_idx = 4 if (abs(action[0]) < 1e-3 and abs(action[1]) < 1e-3) else 0
        step_reward = env._calculate_reward(action_idx, curr_dist, on_canvas)

        terminated = not on_canvas
        truncated = env.step_count >= env.MAX_STEPS

        if terminated or truncated:
            episode_reward, success = env._get_episode_reward()
            step_reward += episode_reward
            if success:
                env.last_reward_components['completion'] = episode_reward
            else:
                env.last_reward_components['incomplete'] = episode_reward
            env.last_reward_components['total'] = step_reward

        # --- Potential-based progress shaping (item #7) ---
        if self.reward_shaping:
            total_points = max(1, len(env.path_points))
            progress = len(env.covered_points) / total_points
            phi_curr = progress * self.SHAPING_SCALE
            phi_prev = self._prev_progress * self.SHAPING_SCALE
            shaping = env.gamma_shaping * phi_curr - phi_prev if hasattr(env, "gamma_shaping") else (phi_curr - phi_prev)
            step_reward += shaping
            self._prev_progress = progress

        # --- Reward normalisation (item #7) ---
        if self.normalize_reward:
            self._reward_rms.update(step_reward)
            norm_reward = step_reward / (self._reward_rms.std + 1e-8)
            norm_reward = float(np.clip(norm_reward, -self.REWARD_CLIP, self.REWARD_CLIP))
        else:
            norm_reward = step_reward

        env.prev_dist_to_path = curr_dist
        env.prev_action = action_idx

        obs = self._build_observation()
        info = {
            'coverage': len(env.covered_points) / max(1, len(env.path_points)),
            'on_canvas': on_canvas,
            'distance': curr_dist,
            'raw_reward': step_reward,
            'reward_components': dict(env.last_reward_components),
        }

        return obs, norm_reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass
