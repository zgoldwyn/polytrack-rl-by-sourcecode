"""
PolyTrack Gymnasium Environment

Connects to the PolyTrack game via WebSocket bridge and provides
a standard Gymnasium interface for RL training.
"""

import asyncio
import json
import time
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import websockets
from gymnasium import spaces


class PolyTrackEnv(gym.Env):
    """
    Gymnasium environment for PolyTrack racing game.
    
    Observation Space (23 dimensions):
        - position (3): Car x, y, z world position
        - velocity (3): Linear velocity vector
        - quaternion (4): Rotation quaternion (x, y, z, w)
        - speed (1): Scalar speed in km/h
        - wheel_contact (4): Boolean per wheel (grounded or not)
        - wheel_skid (4): Skid info per wheel
        - checkpoint_direction (3): Unit vector toward next checkpoint
        - checkpoint_distance (1): Distance to next checkpoint
    
    Action Space (MultiBinary(4)):
        - [0] Accelerate (up)
        - [1] Brake/Reverse (down)
        - [2] Steer Left
        - [3] Steer Right
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        ws_url: str = "ws://localhost:8765",
        max_episode_steps: int = 3000,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.ws_url = ws_url
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        # Action space: 4 binary actions (up, down, left, right)
        self.action_space = spaces.MultiBinary(4)

        # Observation space: 23-dimensional continuous vector
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(23,),
            dtype=np.float32,
        )

        # WebSocket connection
        self._ws = None
        self._loop = asyncio.new_event_loop()
        self._step_count = 0
        self._episode_reward = 0.0

    def _connect(self):
        """Establish WebSocket connection to the bridge."""
        if self._ws is None or self._ws.close_code is not None:
            self._ws = self._loop.run_until_complete(
                websockets.connect(self.ws_url)
            )

    def _send_message(self, message: dict) -> dict:
        """Send a message to the relay and wait for response from browser."""
        self._connect()

        async def _communicate():
            try:
                await self._ws.send(json.dumps(message))
                response = await asyncio.wait_for(self._ws.recv(), timeout=30.0)
                parsed = json.loads(response)
                return parsed
            except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed) as e:
                # Connection lost — reset it and return a dummy response
                self._ws = None
                return {"observation": None, "reward": 0, "done": True, "info": {"error": str(e)}}

        return self._loop.run_until_complete(_communicate())

    def _parse_observation(self, obs_dict: dict) -> np.ndarray:
        """Convert the observation dictionary to a numpy array."""
        if obs_dict is None:
            return np.zeros(23, dtype=np.float32)

        obs = np.zeros(23, dtype=np.float32)

        # Position (3)
        pos = obs_dict.get("position", {})
        obs[0] = pos.get("x", 0.0)
        obs[1] = pos.get("y", 0.0)
        obs[2] = pos.get("z", 0.0)

        # Velocity (3)
        vel = obs_dict.get("velocity", {})
        obs[3] = vel.get("x", 0.0)
        obs[4] = vel.get("y", 0.0)
        obs[5] = vel.get("z", 0.0)

        # Quaternion (4)
        quat = obs_dict.get("quaternion", {})
        obs[6] = quat.get("x", 0.0)
        obs[7] = quat.get("y", 0.0)
        obs[8] = quat.get("z", 0.0)
        obs[9] = quat.get("w", 1.0)

        # Speed (1)
        obs[10] = obs_dict.get("speed", 0.0)

        # Wheel contact (4)
        wheel_contact = obs_dict.get("wheelContact", [0, 0, 0, 0])
        obs[11:15] = wheel_contact[:4]

        # Wheel skid (4)
        wheel_skid = obs_dict.get("wheelSkid", [0, 0, 0, 0])
        obs[15:19] = wheel_skid[:4]

        # Checkpoint direction (3)
        cp_dir = obs_dict.get("checkpointDirection", {})
        obs[19] = cp_dir.get("x", 0.0)
        obs[20] = cp_dir.get("y", 0.0)
        obs[21] = cp_dir.get("z", 0.0)

        # Checkpoint distance (1)
        obs[22] = obs_dict.get("checkpointDistance", 0.0)

        return obs.astype(np.float32)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment and return initial observation."""
        super().reset(seed=seed)

        self._step_count = 0
        self._episode_reward = 0.0

        response = self._send_message({"type": "reset"})
        observation = self._parse_observation(response.get("observation"))
        info = response.get("info", {})

        return observation, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: MultiBinary(4) array [accelerate, brake, left, right]
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        self._step_count += 1

        # Convert action array to dict
        actions = {
            "up": bool(action[0]),
            "down": bool(action[1]),
            "left": bool(action[2]),
            "right": bool(action[3]),
        }

        response = self._send_message({"type": "step", "actions": actions})

        observation = self._parse_observation(response.get("observation"))
        reward = float(response.get("reward", 0.0))
        done = bool(response.get("done", False))
        info = response.get("info", {})

        # Determine terminated vs truncated
        terminated = done and info.get("finished", False)
        truncated = done and not terminated

        # Also truncate if we exceed max steps
        if self._step_count >= self.max_episode_steps:
            truncated = True

        self._episode_reward += reward
        info["episode_reward"] = self._episode_reward
        info["step_count"] = self._step_count

        return observation, reward, terminated, truncated, info

    def render(self):
        """Rendering is handled by the browser."""
        pass

    def close(self):
        """Clean up resources."""
        if self._ws:
            try:
                self._loop.run_until_complete(self._ws.close())
            except Exception:
                pass
        self._loop.close()
