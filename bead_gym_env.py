"""
Gymnasium-compatible wrapper around BeadEnvironment with an expanded
12-D observation space (Tier-1 upgrade item #4).

Observation (12D):
    [0]  target_x        - x of nearest path point
    [1]  target_y        - y of nearest path point
    [2]  pos_x           - bead x position
    [3]  pos_y           - bead y position
    [4]  distance        - distance to nearest path point
    [5]  on_curve        - 1.0 if distance < threshold
    [6]  vel_x           - bead x velocity
    [7]  vel_y           - bead y velocity
    [8]  speed           - |v|, normalised by MAX_SPEED
    [9]  heading         - atan2(vy, vx) / pi   (range -1..1)
    [10] lookahead_x     - path point ~5 steps ahead (relative dx, scaled)
    [11] lookahead_y     - path point ~5 steps ahead (relative dy, scaled)
    [12] progress_ratio  - covered_points / total_points
    [13] steps_remaining - (MAX_STEPS - step_count) / MAX_STEPS

NOTE: this is actually 14D (kept the original 6D layout intact at indices
0-5 for backward compatibility, then appended 8 new features). Pass
obs_dim=14 to the policy. If you want exactly 12D, drop heading and
steps_remaining (see OBS_DIM / _DROP_INDICES below).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from environment import BeadEnvironment


# Set to True to drop 2 features and get a strict 12D observation.
USE_12D = False
_DROP_INDICES = [9, 13]  # heading, steps_remaining -> dropped if USE_12D

OBS_DIM = 12 if USE_12D else 14


class BeadTraceEnv(gym.Env):
    """Gymnasium wrapper exposing a richer observation + discrete action API."""

    metadata = {"render_modes": []}

    def __init__(self, image_path: str | None = None, seed: int = 42):
        super().__init__()
        self._env = BeadEnvironment(image_path=image_path, seed=seed)

        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self._image_path = image_path
        self._seed = seed

    # ------------------------------------------------------------------
    def _lookahead_point(self, steps: int = 5) -> tuple[float, float]:
        """Return relative offset to the path point `steps` ahead of the
        bead's nearest-path index, scaled to roughly [-1, 1]."""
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
        base = env._get_observation()  # 6D: tx, ty, px, py, dist, on_curve

        speed = np.sqrt(env.vel_x ** 2 + env.vel_y ** 2)
        speed_norm = speed / max(env.MAX_SPEED, 1e-6)
        heading = np.arctan2(env.vel_y, env.vel_x) / np.pi  # [-1, 1]

        look_dx, look_dy = self._lookahead_point(steps=5)

        total_points = max(1, len(env.path_points))
        progress_ratio = len(env.covered_points) / total_points

        steps_remaining = (env.MAX_STEPS - env.step_count) / env.MAX_STEPS

        full = np.concatenate([
            base,                                   # 0-5
            np.array([env.vel_x, env.vel_y], dtype=np.float32),  # 6-7
            np.array([speed_norm], dtype=np.float32),            # 8
            np.array([heading], dtype=np.float32),               # 9
            np.array([look_dx, look_dy], dtype=np.float32),      # 10-11
            np.array([progress_ratio], dtype=np.float32),        # 12
            np.array([steps_remaining], dtype=np.float32),       # 13
        ]).astype(np.float32)

        if USE_12D:
            mask = np.ones(full.shape[0], dtype=bool)
            mask[_DROP_INDICES] = False
            full = full[mask]

        return full

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self._env.reset()
        obs = self._build_observation()
        return obs, {}

    def step(self, action: int):
        _, reward, terminated, truncated, info = self._env.step(int(action))
        obs = self._build_observation()
        return obs, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        pass


def make_env(image_path: str | None = None, seed: int = 42):
    """Factory for vectorised env creation (used by make_vec_env)."""
    def _init():
        env = BeadTraceEnv(image_path=image_path, seed=seed)
        return env
    return _init
