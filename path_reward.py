"""
Path-aware reward metrics: discrete Fréchet distance and Dynamic Time
Warping (DTW) between the traced trajectory and the target path
(Tier-1 item #12).

These penalise *order violations* (e.g. tracing the path backwards or
out of sequence) which the simple nearest-point coverage metric misses.

Both functions are O(N*M) and intended for *end-of-episode* evaluation
(not per-step reward, which would be too slow at 1500 steps/episode).
Use `frechet_bonus` / `dtw_bonus` as an additional terminal reward
component, or purely for evaluation/ablation reporting.
"""
from __future__ import annotations

import numpy as np


def discrete_frechet(traj: np.ndarray, path: np.ndarray) -> float:
    """Discrete Fréchet distance between two polylines.

    traj, path: (N, 2) and (M, 2) arrays of points.
    Returns the Fréchet distance (lower = better match, including order).
    """
    n, m = len(traj), len(path)
    if n == 0 or m == 0:
        return float("inf")

    ca = np.full((n, m), -1.0)

    def dist(i, j):
        return float(np.linalg.norm(traj[i] - path[j]))

    def c(i, j):
        if ca[i, j] > -1:
            return ca[i, j]
        if i == 0 and j == 0:
            ca[i, j] = dist(0, 0)
        elif i > 0 and j == 0:
            ca[i, j] = max(c(i - 1, 0), dist(i, 0))
        elif i == 0 and j > 0:
            ca[i, j] = max(c(0, j - 1), dist(0, j))
        elif i > 0 and j > 0:
            ca[i, j] = max(
                min(c(i - 1, j), c(i - 1, j - 1), c(i, j - 1)),
                dist(i, j),
            )
        else:
            ca[i, j] = float("inf")
        return ca[i, j]

    # Iterative DP to avoid recursion depth issues on long trajectories
    ca[0, 0] = dist(0, 0)
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], dist(i, 0))
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], dist(0, j))
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(
                min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]),
                dist(i, j),
            )

    return float(ca[n - 1, m - 1])


def dtw_distance(traj: np.ndarray, path: np.ndarray) -> float:
    """Dynamic Time Warping distance between two polylines (sum of
    matched point distances along the optimal warping path)."""
    n, m = len(traj), len(path)
    if n == 0 or m == 0:
        return float("inf")

    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(np.linalg.norm(traj[i - 1] - path[j - 1]))
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])

    return float(dtw[n, m])


def frechet_bonus(traj: np.ndarray, path: np.ndarray, scale: float = 1.0,
                   max_dist: float = 5.0) -> float:
    """Convert Fréchet distance into a bonus in [0, scale] (1 = perfect
    match, 0 = distance >= max_dist)."""
    d = discrete_frechet(traj, path)
    if not np.isfinite(d):
        return 0.0
    normalised = max(0.0, 1.0 - d / max_dist)
    return scale * normalised


def dtw_bonus(traj: np.ndarray, path: np.ndarray, scale: float = 1.0,
               max_avg_dist: float = 2.0) -> float:
    """Convert average DTW cost-per-point into a bonus in [0, scale]."""
    d = dtw_distance(traj, path)
    if not np.isfinite(d):
        return 0.0
    avg = d / max(len(traj), 1)
    normalised = max(0.0, 1.0 - avg / max_avg_dist)
    return scale * normalised


def downsample(points: np.ndarray, max_points: int = 200) -> np.ndarray:
    """Downsample a trajectory/path to at most `max_points` for tractable
    O(N*M) Fréchet/DTW computation."""
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, max_points).astype(int)
    return points[idx]
