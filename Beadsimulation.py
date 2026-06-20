"""
Bead Simulation Visualization using Panda3D
Real-time 3D visualization of agent performance.
"""
from __future__ import annotations

# pyright: reportAttributeAccessIssue=false

import numpy as np
import cv2
from pathlib import Path
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    OrthographicLens,
    Point3,
    TextNode,
)
from direct.showbase.ShowBase import ShowBase
from direct.task.Task import Task
from panda3d.core import LineSegs, NodePath
from ppo_agent import PPOAgent
from environment import BeadEnvironment


class BeadSimulationVisualizer(ShowBase):
    """Panda3D visualization for bead simulation."""
    
    def __init__(
        self,
        agent: PPOAgent,
        env: BeadEnvironment,
        episode_length: int = 1500,
        trace_image: bool = False,
    ):
        """
        Initialize visualizer.
        
        Args:
            agent: Trained PPO agent
            env: Simulation environment
            episode_length: Max steps per episode
        """
        ShowBase.__init__(self)
        
        self.agent = agent
        self.env = env
        self.episode_length = episode_length
        self.trace_image = trace_image
        self.trace_index = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.episode_finished = False
        
        # History tracking
        self.bead_history: list[tuple[float, float]] = []
        self.path_history: list[tuple[float, float]] = []
        self.last_trail_point: tuple[float, float] | None = None
        
        # Setup scene
        self.setup_scene()
        self.reset_episode()
        
        # Add task
        self.taskMgr.add(self.simulation_step, "SimulationStep")
    
    def setup_scene(self) -> None:
        """Setup 3D scene."""
        # Set background color
        self.setBackgroundColor(0.1, 0.1, 0.15)
        
        # Setup camera with a top-down view of the drawing plane.
        self.disableMouse()
        lens = OrthographicLens()
        lens.setFilmSize(self.env.ARENA * 2.4, self.env.ARENA * 2.4)
        self.cam.node().setLens(lens)
        self.camera.setPos(0, 0, 25)
        self.camera.setHpr(0, -90, 0)
        
        # Arena boundaries (lines)
        arena_size = self.env.ARENA
        lines = LineSegs()
        lines.setColor(0.5, 0.5, 0.5, 1)
        lines.setThickness(2)
        
        # Draw arena square
        corners = [
            (-arena_size, -arena_size, 0),
            (arena_size, -arena_size, 0),
            (arena_size, arena_size, 0),
            (-arena_size, arena_size, 0),
        ]
        for i in range(4):
            lines.moveTo(Point3(*corners[i]))
            lines.drawTo(Point3(*corners[(i + 1) % 4]))
        
        self.render.attachNewNode(lines.create())
        
        # Draw path contour
        if len(self.env.path_points) > 0:
            path_lines = LineSegs()
            path_lines.setColor(0.3, 0.8, 0.3, 0.6)
            path_lines.setThickness(1)
            
            for i in range(len(self.env.path_points) - 1):
                next_index = i + 1
                if next_index in self.env.path_breaks:
                    continue
                p1 = self.env.path_points[i]
                p2 = self.env.path_points[next_index]
                path_lines.moveTo(Point3(p1[0], p1[1], 0.01))
                path_lines.drawTo(Point3(p2[0], p2[1], 0.01))
            
            self.render.attachNewNode(path_lines.create())
        
        self.trail_root = self.render.attachNewNode("drawn_trail")
        
        # Create bead sphere
        self.bead_radius = self.env.BEAD_R
        self.setup_bead()
        
        # Text labels
        self.setup_text()
    
    def setup_bead(self) -> None:
        """Create bead visual."""
        self.bead = self.create_sphere("bead", segments=24, rings=12)
        self.bead.setScale(self.bead_radius)
        self.bead.setPos(self.env.pos_x, self.env.pos_y, self.bead_radius)
        self.bead.setColor(1, 0.2, 0.2, 1)
        self.bead.reparentTo(self.render)

    def create_sphere(self, name: str, segments: int = 24, rings: int = 12) -> NodePath:
        """Create a unit sphere so visualization does not depend on Panda sample models."""
        vertex_format = GeomVertexFormat.getV3n3()
        vertex_data = GeomVertexData(name, vertex_format, Geom.UHStatic)
        vertex = GeomVertexWriter(vertex_data, "vertex")
        normal = GeomVertexWriter(vertex_data, "normal")

        for ring in range(rings + 1):
            theta = np.pi * ring / rings
            z = np.cos(theta)
            ring_radius = np.sin(theta)

            for segment in range(segments):
                phi = 2 * np.pi * segment / segments
                x = ring_radius * np.cos(phi)
                y = ring_radius * np.sin(phi)
                vertex.addData3f(x, y, z)
                normal.addData3f(x, y, z)

        triangles = GeomTriangles(Geom.UHStatic)
        for ring in range(rings):
            for segment in range(segments):
                next_segment = (segment + 1) % segments
                current = ring * segments + segment
                current_next = ring * segments + next_segment
                below = (ring + 1) * segments + segment
                below_next = (ring + 1) * segments + next_segment

                triangles.addVertices(current, below, current_next)
                triangles.addVertices(current_next, below, below_next)
        triangles.closePrimitive()

        geom = Geom(vertex_data)
        geom.addPrimitive(triangles)

        node = GeomNode(name)
        node.addGeom(geom)
        return NodePath(node)
    
    def setup_text(self) -> None:
        """Setup text labels."""
        from direct.gui.OnscreenText import OnscreenText
        
        self.info_text = OnscreenText(
            text="",
            pos=(0, 0.9),
            scale=0.05,
            fg=(1, 1, 1, 1),
            align=TextNode.ACenter,
        )
        
        self.help_text = OnscreenText(
            text="[SPACE] Play/Pause | [R] Reset | [Q] Quit",
            pos=(0, -0.95),
            scale=0.04,
            fg=(0.7, 0.7, 0.7, 1),
            align=TextNode.ACenter,
        )
    
    def reset_episode(self) -> None:
        """Reset episode."""
        self.env.reset()
        if self.trace_image and len(self.env.path_points) > 0:
            start_x, start_y = self.env.path_points[0]
            self.env.pos_x = float(start_x)
            self.env.pos_y = float(start_y)
            self.trace_index = 0
            self.env.covered_points.add(0)
            self.env.prev_dist_to_path = self.env._get_observation()[4]
        self.step_count = 0
        self.total_reward = 0.0
        self.episode_finished = False
        self.env.last_reward_components = self.env._empty_reward_components()
        self.bead_history = [(self.env.pos_x, self.env.pos_y)]
        self.path_history = []
        self.last_trail_point = (self.env.pos_x, self.env.pos_y)
        self.trail_root.getChildren().detach()
        self.paused = False
    
    def simulation_step(self, _task: Task) -> int:
        """Main simulation step."""
        if self.paused:
            return Task.cont

        if self.step_count >= self.episode_length:
            if self.trace_image:
                self.finish_trace_episode("Episode limit reached")
            return Task.cont

        if self.trace_image:
            return self.trace_image_step(_task)
        
        # Get observation
        obs = self.env._get_observation()
        
        # Policy inference (deterministic for visualization)
        action, _ = self.agent.select_action(obs, explore=False)
        
        # Step environment
        _, reward, terminated, truncated, info = self.env.step(action)
        
        self.total_reward += reward
        self.bead_history.append((self.env.pos_x, self.env.pos_y))
        self.path_history.append((self.env.pos_x, self.env.pos_y))
        self.step_count += 1
        
        # Update bead position
        if self.bead:
            self.bead.setPos(self.env.pos_x, self.env.pos_y, self.bead_radius)
        
        # Update text
        self.update_info_text()
        
        # Check episode termination
        if terminated or truncated:
            print(f"Episode ended: Step {self.step_count}, "
                  f"Reward: {self.total_reward:.2f}, "
                  f"Coverage: {info['coverage']:.2%}")
        
        return Task.cont

    def trace_image_step(self, _task: Task) -> int:
        """Move the bead through the extracted image contour and draw its trail."""
        if len(self.env.path_points) == 0:
            return Task.cont

        self.trace_index = min(self.trace_index + 1, len(self.env.path_points) - 1)
        point_x, point_y = self.env.path_points[self.trace_index]
        self.env.pos_x = float(point_x)
        self.env.pos_y = float(point_y)
        self.step_count += 1

        current_point = (self.env.pos_x, self.env.pos_y)
        previous_point = None if self.trace_index in self.env.path_breaks else self.last_trail_point
        step_reward = self.env.calculate_trace_reward(
            previous_point, current_point, self.trace_index
        )
        finished = self.trace_index >= len(self.env.path_points) - 1
        if finished:
            episode_reward, success = self.env._get_episode_reward()
            step_reward += episode_reward
            if success:
                self.env.last_reward_components['completion'] = episode_reward
            else:
                self.env.last_reward_components['incomplete'] = episode_reward
            self.env.last_reward_components['total'] = step_reward
            self.episode_finished = True
        self.total_reward += step_reward

        if self.trace_index not in self.env.path_breaks:
            self.draw_trail_segment(self.last_trail_point, current_point)
        self.last_trail_point = current_point

        if self.bead:
            self.bead.setPos(self.env.pos_x, self.env.pos_y, self.bead_radius)

        self.update_info_text()

        if finished:
            print(
                f"Image drawing complete: "
                f"{len(self.env.covered_points)}/{len(self.env.path_points)} points, "
                f"Reward: {self.total_reward:.2f}"
            )
            return Task.DSDone

        return Task.cont

    def finish_trace_episode(self, reason: str) -> None:
        """Apply completion/incomplete reward when trace mode stops."""
        if self.episode_finished:
            return

        episode_reward, success = self.env._get_episode_reward()
        components = self.env._empty_reward_components()
        if success:
            components['completion'] = episode_reward
        else:
            components['incomplete'] = episode_reward
        components['total'] = episode_reward
        self.env.last_reward_components = components
        self.total_reward += episode_reward
        self.episode_finished = True
        print(
            f"{reason}: {len(self.env.covered_points)}/{len(self.env.path_points)} points, "
            f"Reward: {self.total_reward:.2f}"
        )

    def draw_trail_segment(
        self,
        start: tuple[float, float] | None,
        end: tuple[float, float] | None,
    ) -> None:
        """Draw a short red segment behind the bead."""
        if start is None or end is None:
            return

        trail = LineSegs()
        trail.setColor(1.0, 0.15, 0.1, 1)
        trail.setThickness(4)
        trail.moveTo(Point3(start[0], start[1], 0.04))
        trail.drawTo(Point3(end[0], end[1], 0.04))
        self.trail_root.attachNewNode(trail.create())
    
    def update_info_text(self) -> None:
        """Update information display."""
        obs = self.env._get_observation()
        components = self.env.last_reward_components
        info_str = (
            f"Step: {self.step_count}/{self.episode_length} | "
            f"Reward: {self.total_reward:.2f} | "
            f"Last: {components['total']:.2f} | "
            f"Backtrack: {components['backtrack']:.2f} | "
            f"Coverage: {len(self.env.covered_points)}/{len(self.env.path_points)} | "
            f"Distance: {obs[4]:.3f}"
        )
        self.info_text.setText(info_str)
    
    def on_space_pressed(self) -> None:
        """Toggle pause."""
        self.paused = not self.paused
    
    def on_r_pressed(self) -> None:
        """Reset episode."""
        self.reset_episode()
    
    def visualize(self, duration: int = 30) -> None:
        """
        Run visualization.
        
        Args:
            duration: Duration in seconds (0 = infinite)
        """
        self.accept("space", self.on_space_pressed)
        self.accept("r", self.on_r_pressed)
        self.accept("q", self.quit_app)
        
        print("Visualization started")
        print("[SPACE] to pause/resume")
        print("[R] to reset")
        print("[Q] to quit")
        
        if duration > 0:
            self.taskMgr.doMethodLater(
                duration, self.quit_app, "QuitTask"
            )
        
        self.run()
    
    def quit_app(self, _task: Task | None = None) -> None:
        """Quit application."""
        import sys
        sys.exit()


def resolve_existing_path(path_value: str | None) -> str | None:
    """Resolve CLI paths from either the current directory or this script folder."""
    if path_value is None:
        return None

    path = Path(path_value).expanduser()
    if path.exists() or path.is_absolute():
        return str(path)

    script_relative = Path(__file__).resolve().parent / path
    if script_relative.exists():
        return str(script_relative)

    return str(path)


def save_contour_preview(image_path: str, env: BeadEnvironment) -> Path | None:
    """Save a quick overlay showing the extracted path the bead will trace."""
    img = cv2.imread(image_path)
    if img is None or len(env.path_points) == 0:
        return None

    preview = img.copy()
    img_h, img_w = img.shape[:2]
    scale = (2 * env.BOUNDARY) / max(1, img_w - 1, img_h - 1)

    def arena_to_pixel(point: np.ndarray) -> tuple[int, int]:
        x = int(round(point[0] / scale + (img_w - 1) / 2))
        y = int(round((img_h - 1) / 2 - point[1] / scale))
        return x, y

    for i in range(len(env.path_points) - 1):
        next_index = i + 1
        if next_index in env.path_breaks:
            continue

        cv2.line(
            preview,
            arena_to_pixel(env.path_points[i]),
            arena_to_pixel(env.path_points[next_index]),
            (0, 0, 255),
            3,
            lineType=cv2.LINE_AA,
        )

    output_path = Path(__file__).resolve().parent / (
        f"{Path(image_path).stem}_detected_preview.png"
    )
    if cv2.imwrite(str(output_path), preview):
        return output_path

    return None


def visualize_agent(model_path: str, image_path: str | None = None, 
                    episode_length: int = 1500, duration: int = 0,
                    trace_image: bool = False,
                    save_preview: bool = False) -> None:
    """
    Visualize trained agent.
    
    Args:
        model_path: Path to saved agent model
        image_path: Path to image (optional)
        episode_length: Max steps per episode
        duration: Duration to run (0 = infinite)
    """
    model_path = resolve_existing_path(model_path) or model_path
    image_path = resolve_existing_path(image_path)

    agent = PPOAgent()
    if trace_image:
        print("Trace mode: drawing the extracted image path directly.")
    else:
        print("Loading agent...")
        agent.load(model_path)
    
    print("Creating environment...")
    env = BeadEnvironment(image_path=image_path)
    if save_preview and image_path is not None:
        preview_path = save_contour_preview(image_path, env)
        if preview_path is not None:
            print(f"Detected contour preview saved: {preview_path}")
    
    print("Starting visualization...")
    app = BeadSimulationVisualizer(agent, env, episode_length, trace_image=trace_image)
    app.visualize(duration)


def parse_cli_args(args: list[str]) -> tuple[str, str | None, bool]:
    """Accept either `script.py image.jpg` or `script.py model.npz image.jpg`."""
    model_file = "ppo_agent.npz"
    image_file = None
    save_preview = True

    args = [arg for arg in args if arg != "--preview"]
    if not args:
        default_image = Path(__file__).resolve().parent / "path3.jpeg"
        if default_image.exists():
            print(f"No image argument supplied; using sample image: {default_image}")
            image_file = str(default_image)
        return model_file, image_file, save_preview

    if args[0] in {"--circle", "--default"}:
        return model_file, image_file, save_preview

    first_arg = Path(args[0])
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

    if first_arg.suffix.lower() in image_extensions:
        image_file = args[0]
    else:
        model_file = args[0]
        if len(args) > 1:
            image_file = args[1]

    return model_file, image_file, save_preview


if __name__ == "__main__":
    # Example usage
    import sys
    
    model_file, image_file, save_preview = parse_cli_args(sys.argv[1:])
    
    trace_image = image_file is not None
    if trace_image:
        print(f"Drawing image: {image_file}")
    visualize_agent(
        model_file,
        image_file,
        duration=0,
        trace_image=trace_image,
        save_preview=save_preview,
    )
