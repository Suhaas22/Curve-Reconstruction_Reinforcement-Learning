"""
Bead Physics Environment with Reward Function
Implements exact reward specifications and physics simulation.
"""
from __future__ import annotations

import cv2
import numpy as np
from typing import Optional, Tuple


class BeadEnvironment:
    """Physics-based environment for bead tracing."""
    
    # Environment parameters
    ARENA = 10.0
    BEAD_R = 0.15
    BOUNDARY = ARENA - BEAD_R  # 9.85
    MAX_STEPS = 1500
    
    # Physics parameters
    ACCEL = 8.0
    MAX_SPEED = 6.0
    FRICTION = 12.0
    BOUNCE = 0.2
    TURN_DAMP = 0.3
    DT = 0.016  # 60 FPS
    
    # Reward parameters
    DISTANCE_REDUCTION_COEFF = 1.5
    ON_CURVE_BONUS = 5.0
    OFF_CURVE_PENALTY = -1.0
    NO_CHANGE_PENALTY = -0.2
    NEW_PATH_BONUS = 5.0
    BOUNDARY_PENALTY = -20.0
    BACKTRACK_PENALTY = -2.0
    COMPLETION_BONUS = 500.0
    INCOMPLETE_PENALTY = -10.0
    
    def __init__(self, image_path: Optional[str] = None, seed: int = 42):
        """
        Initialize environment.
        
        Args:
            image_path: Path to image for contour extraction
            seed: Random seed
        """
        np.random.seed(seed)
        self.seed = seed
        
        # Physics state
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.step_count = 0
        
        # Path tracking
        self.path_points: np.ndarray = np.empty((0, 2), dtype=float)
        self.path_breaks: set[int] = set()
        self.covered_points: set[int] = set()
        self.coverage_threshold = 0.5
        
        # Previous state for reward calculation
        self.prev_dist_to_path = 0.0
        self.prev_action = 4  # NO_CHANGE
        self.hit_boundary = False
        self.last_reward_components: dict[str, float] = self._empty_reward_components()
        
        # Load image contours if provided
        if image_path:
            self.load_contours(image_path)
        else:
            # Default simple circular path for testing
            self._create_default_path()
    
    def _create_default_path(self):
        """Create a default circular path for testing."""
        angles = np.linspace(0, 2 * np.pi, 100)
        radius = 4.0
        path_points = []
        self.path_breaks = set()
        for angle in angles:
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            path_points.append((x, y))
        self.path_points = np.array(path_points, dtype=float)
    
    def load_contours(self, image_path: str):
        """
        Load and extract contours from image.
        
        Args:
            image_path: Path to image file
        """
        img = cv2.imread(image_path)
        if img is None:
            print(f"Warning: Could not load image {image_path}")
            self._create_default_path()
            return
        
        working_img = self._resize_for_path_extraction(img)
        img_h, img_w = working_img.shape[:2]
        foreground = self._create_foreground_mask(working_img)

        foreground_ratio = cv2.countNonZero(foreground) / max(1, foreground.size)
        paths = []
        extraction_mode = "stroke"
        if foreground_ratio <= 0.20:
            paths = self._extract_stroke_paths(foreground)

        if not paths:
            extraction_mode = "contour"
            paths = self._extract_contour_paths(foreground)

        if not paths:
            print("Warning: No drawable contours found in image")
            self._create_default_path()
            return

        path_infos = []
        for path in paths:
            arena_path = self._pixel_path_to_arena(path, img_w, img_h)
            length = self._path_length(arena_path)
            if length >= 0.1:
                path_infos.append((length, arena_path))

        if not path_infos:
            print("Warning: Extracted contours were too small to draw")
            self._create_default_path()
            return

        path_infos.sort(key=lambda item: item[0], reverse=True)
        total_length = sum(length for length, _ in path_infos)
        total_points = 1000
        resampled_paths = []
        self.path_breaks = set()

        for length, points in path_infos:
            num_points = max(20, int(total_points * length / total_length))
            resampled = self._resample_path(points, num_points=num_points)
            if len(resampled_paths) > 0:
                self.path_breaks.add(sum(len(path) for path in resampled_paths))
            resampled_paths.append(resampled)

        self.path_points = np.vstack(resampled_paths)
        print(
            f"Loaded image path: {len(self.path_points)} points "
            f"from {len(resampled_paths)} {extraction_mode}(s)"
        )

    @staticmethod
    def _resize_for_path_extraction(img: np.ndarray, max_dim: int = 1200) -> np.ndarray:
        """Resize very large images before path extraction while preserving aspect ratio."""
        img_h, img_w = img.shape[:2]
        largest_dim = max(img_h, img_w)
        if largest_dim <= max_dim:
            return img

        scale = max_dim / largest_dim
        new_size = (max(1, round(img_w * scale)), max(1, round(img_h * scale)))
        return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _create_foreground_mask(img: np.ndarray) -> np.ndarray:
        """Create a binary mask for the drawn ink, supporting dark or light backgrounds."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        border_pixels = np.concatenate(
            [blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]]
        )
        threshold_mode = cv2.THRESH_BINARY_INV
        if np.median(border_pixels) < 127:
            threshold_mode = cv2.THRESH_BINARY

        _, foreground = cv2.threshold(
            blurred, 0, 255, threshold_mode + cv2.THRESH_OTSU
        )
        kernel = np.ones((3, 3), np.uint8)
        return cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)

    def _extract_stroke_paths(self, foreground: np.ndarray) -> list[np.ndarray]:
        """Extract centerline paths from thin line drawings."""
        skeleton = self._zhang_suen_thinning(foreground)
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            skeleton, connectivity=8
        )

        paths = []
        for component_id in range(1, component_count):
            area = int(stats[component_id, cv2.CC_STAT_AREA])
            if area < 10:
                continue

            component_mask = (labels == component_id).astype(np.uint8)
            ordered_path = self._order_skeleton_component(component_mask)
            if len(ordered_path) >= 2:
                paths.append(ordered_path)

        return paths

    @staticmethod
    def _extract_contour_paths(foreground: np.ndarray) -> list[np.ndarray]:
        """Extract closed outside contours for filled silhouettes."""
        contours, _ = cv2.findContours(
            foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            return []

        image_area = foreground.shape[0] * foreground.shape[1]
        paths = []
        for contour in contours:
            length = cv2.arcLength(contour, True)
            area = cv2.contourArea(contour)
            if length < 10 or area < image_area * 0.0005:
                continue

            points = contour.reshape(-1, 2).astype(float)
            if len(points) >= 2 and not np.allclose(points[0], points[-1]):
                points = np.vstack([points, points[0]])
            paths.append(points)

        return paths

    @staticmethod
    def _zhang_suen_thinning(foreground: np.ndarray, max_iterations: int = 200) -> np.ndarray:
        """Thin a binary mask into a one-pixel centerline using Zhang-Suen thinning."""
        image = (foreground > 0).astype(np.uint8)
        image[[0, -1], :] = 0
        image[:, [0, -1]] = 0

        def transitions(start: np.ndarray, end: np.ndarray) -> np.ndarray:
            return ((start == 0) & (end == 1)).astype(np.uint8)

        for _ in range(max_iterations):
            changed = False

            for step in (0, 1):
                p2 = image[:-2, 1:-1]
                p3 = image[:-2, 2:]
                p4 = image[1:-1, 2:]
                p5 = image[2:, 2:]
                p6 = image[2:, 1:-1]
                p7 = image[2:, :-2]
                p8 = image[1:-1, :-2]
                p9 = image[:-2, :-2]
                p1 = image[1:-1, 1:-1]

                neighbor_count = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                transition_count = (
                    transitions(p2, p3)
                    + transitions(p3, p4)
                    + transitions(p4, p5)
                    + transitions(p5, p6)
                    + transitions(p6, p7)
                    + transitions(p7, p8)
                    + transitions(p8, p9)
                    + transitions(p9, p2)
                )

                if step == 0:
                    removable = (
                        (p1 == 1)
                        & (neighbor_count >= 2)
                        & (neighbor_count <= 6)
                        & (transition_count == 1)
                        & ((p2 * p4 * p6) == 0)
                        & ((p4 * p6 * p8) == 0)
                    )
                else:
                    removable = (
                        (p1 == 1)
                        & (neighbor_count >= 2)
                        & (neighbor_count <= 6)
                        & (transition_count == 1)
                        & ((p2 * p4 * p8) == 0)
                        & ((p2 * p6 * p8) == 0)
                    )

                if np.any(removable):
                    image[1:-1, 1:-1][removable] = 0
                    changed = True

            if not changed:
                break

        return image

    @staticmethod
    def _order_skeleton_component(component_mask: np.ndarray) -> np.ndarray:
        """Turn a connected skeleton component into a smooth drawable pixel path."""
        pixels = [tuple(map(int, point)) for point in np.argwhere(component_mask > 0)]
        if len(pixels) <= 1:
            return np.empty((0, 2), dtype=float)

        pixel_set = set(pixels)
        offsets = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

        def neighbors(pixel: tuple[int, int]) -> list[tuple[int, int]]:
            y, x = pixel
            result = []
            for dy, dx in offsets:
                neighbor = (y + dy, x + dx)
                if neighbor in pixel_set:
                    result.append(neighbor)
            return result

        degrees = {pixel: len(neighbors(pixel)) for pixel in pixels}
        endpoints = [pixel for pixel, degree in degrees.items() if degree == 1]
        if endpoints:
            start = min(endpoints, key=lambda pixel: (pixel[1], pixel[0]))
        else:
            start = min(pixels, key=lambda pixel: (pixel[1], pixel[0]))

        path = [start]
        visited = {start}
        previous = None
        current = start

        def choose_smooth_next(
            candidates: list[tuple[int, int]],
            prev_pixel: tuple[int, int] | None,
            current_pixel: tuple[int, int],
        ) -> tuple[int, int]:
            if prev_pixel is None:
                return min(candidates, key=lambda pixel: (pixel[1], pixel[0]))

            current_y, current_x = current_pixel
            prev_y, prev_x = prev_pixel
            direction_y = current_y - prev_y
            direction_x = current_x - prev_x
            direction_norm = max(
                1e-6, float(np.hypot(direction_y, direction_x))
            )

            def score(pixel: tuple[int, int]) -> tuple[float, float]:
                next_y, next_x = pixel
                candidate_y = next_y - current_y
                candidate_x = next_x - current_x
                candidate_norm = max(
                    1e-6, float(np.hypot(candidate_y, candidate_x))
                )
                alignment = (
                    direction_y * candidate_y + direction_x * candidate_x
                ) / (direction_norm * candidate_norm)
                return (-alignment, candidate_norm)

            return min(candidates, key=score)

        for _ in range(len(pixels) + 2):
            current_neighbors = [
                neighbor for neighbor in neighbors(current) if neighbor != previous
            ]
            unvisited_neighbors = [
                neighbor for neighbor in current_neighbors if neighbor not in visited
            ]

            if not unvisited_neighbors:
                if not endpoints and start in current_neighbors and len(path) > 2:
                    path.append(start)
                break

            next_pixel = choose_smooth_next(unvisited_neighbors, previous, current)
            previous, current = current, next_pixel
            path.append(current)
            visited.add(current)

        return np.array([[x, y] for y, x in path], dtype=float)

    def _pixel_path_to_arena(
        self, points: np.ndarray, img_w: int, img_h: int
    ) -> np.ndarray:
        """Map pixel coordinates into the arena without stretching the image."""
        if len(points) == 0:
            return np.empty((0, 2), dtype=float)

        scale = (2 * self.BOUNDARY) / max(1, img_w - 1, img_h - 1)
        arena_points = np.empty_like(points, dtype=float)
        arena_points[:, 0] = (points[:, 0] - (img_w - 1) / 2) * scale
        arena_points[:, 1] = ((img_h - 1) / 2 - points[:, 1]) * scale
        return arena_points

    @staticmethod
    def _path_length(points: np.ndarray) -> float:
        """Return the total length of a polyline."""
        if len(points) <= 1:
            return 0.0

        return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    
    @staticmethod
    def _resample_path(points: np.ndarray, num_points: int = 100) -> np.ndarray:
        """Resample path to have uniform number of points."""
        if len(points) <= 1:
            return points
        
        # Calculate cumulative distances
        distances = np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1))
        cumsum_distances = np.concatenate(([0], np.cumsum(distances)))
        total_distance = cumsum_distances[-1]
        
        if total_distance == 0:
            return points
        
        # Interpolate new points
        new_distances = np.linspace(0, total_distance, num_points)
        resampled = np.zeros((num_points, 2))
        
        for i, dist in enumerate(new_distances):
            idx = np.searchsorted(cumsum_distances, dist) - 1
            idx = np.clip(idx, 0, len(points) - 2)
            
            segment_dist = cumsum_distances[idx + 1] - cumsum_distances[idx]
            if segment_dist > 0:
                t = (dist - cumsum_distances[idx]) / segment_dist
            else:
                t = 0
            
            resampled[i] = (1 - t) * points[idx] + t * points[idx + 1]
        
        return resampled
    
    def reset(self) -> Tuple[np.ndarray, dict[str, object]]:
        """
        Reset environment to initial state.
        
        Returns:
            observation: Initial 6D state vector
            info: Metadata dictionary
        """
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.step_count = 0
        self.covered_points = set()
        self.prev_action = 4
        self.hit_boundary = False
        self.last_reward_components = self._empty_reward_components()
        
        obs = self._get_observation()
        self.prev_dist_to_path = obs[4]  # Distance feature
        
        return obs, {}

    @staticmethod
    def _empty_reward_components() -> dict[str, float]:
        """Return zeroed reward components for debugging/display."""
        return {
            'distance_reduction': 0.0,
            'on_curve': 0.0,
            'off_curve': 0.0,
            'no_change': 0.0,
            'new_path': 0.0,
            'boundary': 0.0,
            'backtrack': 0.0,
            'completion': 0.0,
            'incomplete': 0.0,
            'total': 0.0,
        }
    
    def _find_closest_path_point(self) -> Tuple[float, float, float, int]:
        """
        Find closest point on path to current bead position.
        
        Returns:
            closest_x: X coordinate of closest point
            closest_y: Y coordinate of closest point
            distance: Euclidean distance to closest point
            closest_idx: Index of closest path point
        """
        if len(self.path_points) == 0:
            return 0.0, 0.0, self.ARENA * 2, -1
        
        distances = np.sqrt(
            (self.path_points[:, 0] - self.pos_x) ** 2 +
            (self.path_points[:, 1] - self.pos_y) ** 2
        )
        closest_idx = np.argmin(distances)
        closest_x, closest_y = self.path_points[closest_idx]
        distance = distances[closest_idx]
        
        return float(closest_x), float(closest_y), float(distance), int(closest_idx)
    
    def _get_observation(self) -> np.ndarray:
        """
        Get 6D observation vector.
        
        Returns:
            obs: [target_x, target_y, pos_x, pos_y, distance, on_curve]
        """
        target_x, target_y, distance, _ = self._find_closest_path_point()
        on_curve = 1.0 if distance < 0.5 else 0.0
        
        obs = np.array([
            target_x,
            target_y,
            self.pos_x,
            self.pos_y,
            distance,
            on_curve
        ], dtype=np.float32)
        
        return obs
    
    def _get_action_acceleration(self, action: int) -> Tuple[float, float]:
        """Convert action to acceleration vector."""
        action_map = {
            0: (0, 1),      # UP (+Y)
            1: (0, -1),     # DOWN (-Y)
            2: (1, 0),      # RIGHT (+X) - mapped to X
            3: (-1, 0),     # LEFT (-X)
            4: (0, 0),      # NO_CHANGE
        }
        return action_map.get(action, (0, 0))
    
    def _update_physics(self, action: int):
        """Update physics simulation."""
        ax, ay = self._get_action_acceleration(action)
        self.hit_boundary = False
        
        # Detect direction change for turn damping
        prev_vel_mag = np.sqrt(self.vel_x ** 2 + self.vel_y ** 2)
        if prev_vel_mag > 0 and (ax != 0 or ay != 0):
            curr_dir = np.arctan2(self.vel_y, self.vel_x)
            action_dir = np.arctan2(ay, ax)
            angle_diff = abs(curr_dir - action_dir)
            
            if angle_diff > 0.1:  # Direction change detected
                self.vel_x *= self.TURN_DAMP
                self.vel_y *= self.TURN_DAMP
        
        # Update velocity
        self.vel_x += ax * self.ACCEL * self.DT
        self.vel_y += ay * self.ACCEL * self.DT
        
        # Apply friction (velocity decay when no input)
        if ax == 0:
            self.vel_x -= self.vel_x * self.FRICTION * self.DT
        if ay == 0:
            self.vel_y -= self.vel_y * self.FRICTION * self.DT
        
        # Cap velocity to MAX_SPEED
        speed = np.sqrt(self.vel_x ** 2 + self.vel_y ** 2)
        if speed > self.MAX_SPEED:
            self.vel_x *= self.MAX_SPEED / speed
            self.vel_y *= self.MAX_SPEED / speed
        
        # Update position
        self.pos_x += self.vel_x * self.DT
        self.pos_y += self.vel_y * self.DT
        
        # Handle boundary collisions
        if self.pos_x > self.BOUNDARY:
            self.hit_boundary = True
            self.pos_x = self.BOUNDARY
            self.vel_x = -abs(self.vel_x) * self.BOUNCE
        elif self.pos_x < -self.BOUNDARY:
            self.hit_boundary = True
            self.pos_x = -self.BOUNDARY
            self.vel_x = abs(self.vel_x) * self.BOUNCE
        
        if self.pos_y > self.BOUNDARY:
            self.hit_boundary = True
            self.pos_y = self.BOUNDARY
            self.vel_y = -abs(self.vel_y) * self.BOUNCE
        elif self.pos_y < -self.BOUNDARY:
            self.hit_boundary = True
            self.pos_y = -self.BOUNDARY
            self.vel_y = abs(self.vel_y) * self.BOUNCE
    
    def _calculate_reward(self, action: int, curr_dist: float, on_canvas: bool) -> float:
        """
        Calculate reward using exact specification.
        
        Args:
            action: Action taken
            curr_dist: Distance to path
            on_canvas: Whether bead is within bounds
            
        Returns:
            reward: Calculated reward value
        """
        components = self._empty_reward_components()
        _, _, _, closest_idx = self._find_closest_path_point()
        on_curve = curr_dist < self.coverage_threshold
        
        # 1. Distance reduction reward
        components['distance_reduction'] = (
            self.DISTANCE_REDUCTION_COEFF * (self.prev_dist_to_path - curr_dist)
        )
        
        # 2-3. On-curve bonus/penalty
        if on_curve:
            components['on_curve'] = self.ON_CURVE_BONUS
        else:
            components['off_curve'] = self.OFF_CURVE_PENALTY
        
        # 4. No-change penalty
        if action == 4:
            components['no_change'] = self.NO_CHANGE_PENALTY
        
        # 5 and 7. New path discovery or backtracking
        if on_curve and closest_idx >= 0:
            if closest_idx in self.covered_points:
                components['backtrack'] = self.BACKTRACK_PENALTY
            else:
                self.covered_points.add(closest_idx)
                components['new_path'] = self.NEW_PATH_BONUS
        
        # 6. Boundary penalty
        if not on_canvas:
            components['boundary'] = self.BOUNDARY_PENALTY
        
        reward = sum(components.values())
        components['total'] = reward
        self.last_reward_components = components
        return reward

    def calculate_trace_reward(
        self,
        previous_pos: tuple[float, float] | None,
        current_pos: tuple[float, float],
        path_index: int,
    ) -> float:
        """
        Calculate reward for direct image tracing.

        Uses the same reward table as environment stepping.
        """
        if len(self.path_points) == 0 or path_index < 0:
            return 0.0

        self.pos_x, self.pos_y = current_pos
        _, _, distance, closest_idx = self._find_closest_path_point()
        components = self._empty_reward_components()
        on_curve = distance < self.coverage_threshold

        components['distance_reduction'] = (
            self.DISTANCE_REDUCTION_COEFF * (self.prev_dist_to_path - distance)
        )

        if on_curve:
            components['on_curve'] = self.ON_CURVE_BONUS
        else:
            components['off_curve'] = self.OFF_CURVE_PENALTY

        if previous_pos is not None and np.allclose(previous_pos, current_pos):
            components['no_change'] = self.NO_CHANGE_PENALTY

        if on_curve and closest_idx >= 0:
            if closest_idx in self.covered_points:
                components['backtrack'] = self.BACKTRACK_PENALTY
            else:
                self.covered_points.add(closest_idx)
                components['new_path'] = self.NEW_PATH_BONUS

        reward = sum(components.values())
        components['total'] = reward
        self.last_reward_components = components
        self.prev_dist_to_path = distance
        return reward
    
    def _get_episode_reward(self) -> Tuple[float, bool]:
        """
        Calculate end-of-episode rewards.
        
        Returns:
            reward: Completion bonus/penalty
            success: Whether episode was successful (≥80% coverage)
        """
        if len(self.path_points) == 0:
            return 0.0, False
        
        coverage = len(self.covered_points) / len(self.path_points)
        success = coverage >= 0.80
        
        if success:
            return self.COMPLETION_BONUS, True
        else:
            return self.INCOMPLETE_PENALTY, False
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        """
        Execute one environment step.
        
        Args:
            action: Action index (0-4)
            
        Returns:
            observation: Next observation
            reward: Step reward
            terminated: Whether episode ended
            truncated: Whether step limit reached
            info: Metadata
        """
        # Update physics
        self._update_physics(action)
        self.step_count += 1
        
        # Get new observation
        next_obs = self._get_observation()
        curr_dist = next_obs[4]
        
        # Check if the bead tried to leave the canvas before collision clamping.
        on_canvas = not self.hit_boundary
        
        # Calculate step reward
        step_reward = self._calculate_reward(action, curr_dist, on_canvas)
        
        # Check termination conditions
        terminated = False
        truncated = self.step_count >= self.MAX_STEPS
        
        # Add end-of-episode reward
        if terminated or truncated:
            episode_reward, success = self._get_episode_reward()
            step_reward += episode_reward
            if success:
                self.last_reward_components['completion'] = episode_reward
            else:
                self.last_reward_components['incomplete'] = episode_reward
            self.last_reward_components['total'] = step_reward
        
        # Prepare info
        info = {
            'coverage': len(self.covered_points) / max(1, len(self.path_points)),
            'on_canvas': on_canvas,
            'distance': curr_dist,
            'reward_components': dict(self.last_reward_components),
        }
        
        # Update previous state
        self.prev_dist_to_path = curr_dist
        self.prev_action = action
        
        return next_obs, step_reward, terminated, truncated, info
