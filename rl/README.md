# PolyTrack Reinforcement Learning Agent

A reinforcement learning system to train an agent to play PolyTrack, a 3D racing game using Ammo.js physics.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Training Loop (Python)                 │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │  PPO Agent  │  │ Replay Buffer│  │  Neural Net   │  │
│  └──────┬──────┘  └──────────────┘  └───────────────┘  │
│         │                                                │
│  ┌──────▼──────────────────────────────────────────┐    │
│  │           Gymnasium Environment                  │    │
│  │  (polytrack_env.py)                             │    │
│  └──────┬──────────────────────────────────────────┘    │
└─────────┼───────────────────────────────────────────────┘
          │ WebSocket
┌─────────▼───────────────────────────────────────────────┐
│              Browser Bridge (bridge.js)                   │
│  Injected into PolyTrack via Puppeteer/Playwright        │
│  - Reads game state (position, speed, checkpoints)       │
│  - Sends control inputs (up/down/left/right)             │
│  - Manages episode resets                                │
└─────────────────────────────────────────────────────────┘
```

## Components

1. **`bridge/`** - Browser-side JavaScript that hooks into the game
   - `game_hook.js` - Injected script that exposes game state and accepts actions
   - `ws_bridge.js` - WebSocket server connecting Python ↔ Browser

2. **`env/`** - Gymnasium-compatible environment
   - `polytrack_env.py` - Main environment class
   - `observation.py` - State observation processing

3. **`agent/`** - RL agent implementation
   - `network.py` - Neural network architecture (Actor-Critic)
   - `ppo.py` - PPO training algorithm
   - `train.py` - Training script

4. **`config/`** - Configuration files
   - `training_config.yaml` - Hyperparameters and settings

## Setup

```bash
# Install Python dependencies
pip install -r rl/requirements.txt

# Install Node dependencies for the browser bridge
cd rl/bridge
npm install

# Start training
python -m rl.agent.train
```

## State Space (Observation)

| Feature | Dimensions | Description |
|---------|-----------|-------------|
| Position | 3 | Car x, y, z world position |
| Velocity | 3 | Linear velocity vector |
| Rotation | 4 | Quaternion (x, y, z, w) |
| Speed | 1 | Scalar speed in km/h |
| Wheel Contact | 4 | Boolean per wheel |
| Wheel Skid | 4 | Skid info per wheel |
| Checkpoint Dir | 3 | Direction to next checkpoint |
| Checkpoint Dist | 1 | Distance to next checkpoint |
| **Total** | **23** | |

## Action Space

Discrete multi-binary (4 actions, each on/off):
- `[0]` Accelerate (up)
- `[1]` Brake/Reverse (down)
- `[2]` Steer Left
- `[3]` Steer Right

## Reward Function

- **Progress reward**: +reward proportional to distance gained toward next checkpoint
- **Checkpoint bonus**: +100 for reaching a checkpoint
- **Speed reward**: Small bonus for maintaining speed
- **Finish bonus**: +1000 for completing the track
- **Collision penalty**: -10 for hard collisions
- **Time penalty**: -0.1 per step (encourages faster completion)
- **Off-track penalty**: -50 for falling off the track
