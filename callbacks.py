"""
Custom callbacks for SB3 training:
  - EntropyAnnealCallback: linearly (or geometrically) anneal the entropy
    coefficient β from β_0 to β_final over training (Tier-1 item #2).
  - CurriculumCallback: optional, advances through staged images based on
    rolling coverage (Tier-1 item #8). Disabled by default.
"""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EntropyAnnealCallback(BaseCallback):
    """Anneal model.ent_coef geometrically:

        beta_t = beta_0 * (beta_final / beta_0) ** (t / T)

    where t = current timestep, T = total_timesteps.
    """

    def __init__(self, beta_start: float = 0.01, beta_final: float = 0.001,
                 total_timesteps: int = 1_000_000, verbose: int = 0):
        super().__init__(verbose)
        self.beta_start = beta_start
        self.beta_final = beta_final
        self.total_timesteps = total_timesteps

    def _on_step(self) -> bool:
        progress = min(1.0, self.num_timesteps / max(1, self.total_timesteps))
        ratio = self.beta_final / self.beta_start
        beta_t = self.beta_start * (ratio ** progress)

        # SB3's PPO reads ent_coef as a plain float each rollout from
        # self.model.ent_coef
        self.model.ent_coef = float(beta_t)

        if self.verbose and self.num_timesteps % 10_000 == 0:
            print(f"[EntropyAnneal] step={self.num_timesteps} "
                  f"ent_coef={beta_t:.5f}")

        return True


class CurriculumCallback(BaseCallback):
    """Switches the training image once rolling-average coverage on the
    current stage exceeds `coverage_threshold`.

    `stage_images` is a list of image paths (or None for the default
    circular path) defining the curriculum order. Requires the underlying
    env to expose `_env` (BeadTraceEnv -> BeadEnvironment) and support
    re-initialising path points; the simplest robust approach is to swap
    each sub-env's BeadEnvironment instance.
    """

    def __init__(self, stage_images: list[str | None],
                 coverage_threshold: float = 0.8,
                 window: int = 20, verbose: int = 0):
        super().__init__(verbose)
        self.stage_images = stage_images
        self.coverage_threshold = coverage_threshold
        self.window = window
        self.stage_idx = 0
        self.coverage_history: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "coverage" in info:
                self.coverage_history.append(info["coverage"])

        if len(self.coverage_history) >= self.window:
            recent = self.coverage_history[-self.window:]
            if np.mean(recent) >= self.coverage_threshold:
                if self.stage_idx < len(self.stage_images) - 1:
                    self.stage_idx += 1
                    new_image = self.stage_images[self.stage_idx]
                    if self.verbose:
                        print(f"[Curriculum] advancing to stage "
                              f"{self.stage_idx}: {new_image}")
                    self._swap_env_image(new_image)
                    self.coverage_history.clear()

        return True

    def _swap_env_image(self, image_path: str | None):
        from environment import BeadEnvironment

        def _set(env):
            base = env
            # unwrap Monitor / vec-env wrappers if present
            while hasattr(base, "env"):
                base = base.env
            if hasattr(base, "_env"):
                base._env = BeadEnvironment(image_path=image_path,
                                             seed=base._seed)
                base._image_path = image_path

        try:
            self.training_env.env_method("unwrapped")  # no-op probe
        except Exception:
            pass

        # SB3 VecEnv: call a helper on each sub-env via env_method if defined,
        # else fall back to direct attribute access for DummyVecEnv.
        try:
            for sub_env in self.training_env.envs:  # DummyVecEnv
                _set(sub_env)
        except AttributeError:
            if self.verbose:
                print("[Curriculum] could not swap image on this VecEnv type")
