"""
Curriculum-aware environment factory (Tier-1 item #8).

Stage 1 (epochs 0-30):   circular path only (image_path=None)
Stage 2 (31-80):         simple convex shapes (e.g. Circle.jpeg)
Stage 3 (81-150):        multi-stroke images (e.g. path1.jpeg, path2.jpeg)
Stage 4 (151+):          any image (path3.jpeg, full set)

Auto-advances when rolling-average coverage >= threshold (default 0.8).

Because SB3 VecEnvs don't make it trivial to hot-swap the underlying
image mid-training across subprocesses, this module provides a
`CurriculumVecEnvWrapper` for DummyVecEnv (single process) which is the
simplest robust option for a BTP-scale project. For SubprocVecEnv,
restart training with `--resume` pointing at the next stage's checkpoint
instead (simpler and just as effective for a thesis timeline).
"""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

from environment import BeadEnvironment


# Default 4-stage curriculum. Edit paths to match your dataset.
DEFAULT_CURRICULUM = [
    None,            # Stage 1: default circular path
    "Circle.jpeg",   # Stage 2: simple convex shape
    "path1.jpeg",    # Stage 3: multi-stroke image
    "path3.jpeg",    # Stage 4: hardest / any image
]


class CurriculumVecEnvWrapper(VecEnvWrapper):
    """Wraps a DummyVecEnv of BeadTraceEnv (or continuous variant) and
    swaps each sub-env's target image once the rolling average coverage
    over `window` episodes exceeds `coverage_threshold`."""

    def __init__(self, venv, curriculum: list | None = None,
                 coverage_threshold: float = 0.8, window: int = 20,
                 verbose: bool = True):
        super().__init__(venv)
        self.curriculum = curriculum or DEFAULT_CURRICULUM
        self.coverage_threshold = coverage_threshold
        self.window = window
        self.verbose = verbose

        self.stage_idx = 0
        self.coverage_history: list[float] = []

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()

        for info in infos:
            if "coverage" in info:
                self.coverage_history.append(info["coverage"])

        if len(self.coverage_history) >= self.window:
            recent = self.coverage_history[-self.window:]
            if np.mean(recent) >= self.coverage_threshold:
                if self.stage_idx < len(self.curriculum) - 1:
                    self.stage_idx += 1
                    self._advance_stage()
                    self.coverage_history.clear()

        return obs, rewards, dones, infos

    def _advance_stage(self):
        new_image = self.curriculum[self.stage_idx]
        if self.verbose:
            print(f"\n[Curriculum] -> Stage {self.stage_idx + 1}/"
                  f"{len(self.curriculum)}: image={new_image}\n")

        try:
            sub_envs = self.venv.envs  # DummyVecEnv
        except AttributeError:
            print("[Curriculum] Wrapped VecEnv has no `.envs` "
                  "(SubprocVecEnv?) — cannot hot-swap images. "
                  "Use single-process DummyVecEnv for curriculum mode.")
            return

        for env in sub_envs:
            target = env
            while hasattr(target, "env"):
                target = target.env
            if hasattr(target, "_env"):
                target._env = BeadEnvironment(image_path=new_image,
                                               seed=target._seed)
                target._image_path = new_image
