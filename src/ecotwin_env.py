import gymnasium as gym
import numpy as np
from gymnasium import spaces


class EcoTwinEnv(gym.Env):
    """Lightweight 2D grid environment for urban carbon dispersal."""

    def __init__(self, grid_size: int = 10, max_steps: int = 50):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.step_count = 0

        # Actions: 0=no-op, 1=air filtration, 2=traffic reroute, 3=green zone boost
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0.0, high=100.0, shape=(grid_size, grid_size), dtype=np.float32
        )

        self.grid = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.wind_shift = (0, 1)  # Drift direction (dy, dx)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.grid = self.np_random.uniform(
            10.0, 40.0, size=(self.grid_size, self.grid_size)
        ).astype(np.float32)
        return self.grid.copy(), {}

    def _disperse(self):
        # Simplified diffusion + wind advection approximation
        neighbors = (
            np.roll(self.grid, 1, axis=0)
            + np.roll(self.grid, -1, axis=0)
            + np.roll(self.grid, 1, axis=1)
            + np.roll(self.grid, -1, axis=1)
        ) / 4.0
        advected = np.roll(neighbors, self.wind_shift, axis=(0, 1))
        self.grid = np.clip(0.6 * self.grid + 0.4 * advected, 0.0, 100.0).astype(
            np.float32
        )

    def step(self, action):
        self.step_count += 1
        intervention_cost = 0.0

        if action == 1:
            self.grid = np.maximum(0.0, self.grid - 3.0).astype(np.float32)
            intervention_cost = 1.5
        elif action == 2:
            self.grid = np.maximum(0.0, self.grid * 0.92).astype(np.float32)
            intervention_cost = 1.0
        elif action == 3:
            self.grid[2:-2, 2:-2] = np.maximum(
                0.0, self.grid[2:-2, 2:-2] - 4.0
            ).astype(np.float32)
            intervention_cost = 0.8

        self._disperse()
        # Baseline urban emissions per step
        self.grid = np.clip(self.grid + 1.2, 0.0, 100.0).astype(np.float32)

        mean_carbon = float(np.mean(self.grid))
        reward = -mean_carbon - intervention_cost
        terminated = self.step_count >= self.max_steps
        return (
            self.grid.copy(),
            reward,
            terminated,
            False,
            {"mean_carbon": mean_carbon},
        )
