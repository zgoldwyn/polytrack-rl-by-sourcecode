"""
Play script - Watch a trained agent play PolyTrack.

Loads a trained model and runs it in the game with rendering enabled.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rl.env.polytrack_env import PolyTrackEnv
from rl.agent.train import load_config, make_env


def play(model_path: str, config_path: str = None, slow: bool = False):
    """
    Run a trained agent in the game.
    
    Args:
        model_path: Path to the saved model
        config_path: Path to training config
        slow: If True, add delays between steps for better visualization
    """
    config = load_config(config_path)
    
    env = DummyVecEnv([make_env(config)])
    
    # Load normalization stats if available
    norm_path = Path(model_path).parent / "vec_normalize.pkl"
    if norm_path.exists():
        env = VecNormalize.load(str(norm_path), env)
        env.training = False
        env.norm_reward = False

    model = PPO.load(model_path, env=env)

    print("[Play] Agent loaded. Starting game...")
    print("[Play] Press Ctrl+C to stop")
    print()

    episode = 0
    try:
        while True:
            episode += 1
            obs = env.reset()
            done = False
            total_reward = 0
            steps = 0

            print(f"--- Episode {episode} ---")

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                total_reward += reward[0]
                steps += 1

                if slow:
                    time.sleep(1 / 30)  # ~30 FPS visualization

                # Print progress every 100 steps
                if steps % 100 == 0:
                    speed = info[0].get("speed", 0) if info else 0
                    checkpoints = info[0].get("checkpoints_reached", 0) if info else 0
                    print(f"  Step {steps}: speed={speed:.1f} km/h, "
                          f"checkpoints={checkpoints}, reward={total_reward:.1f}")

            finished = info[0].get("finished", False) if info else False
            status = "FINISHED!" if finished else "failed"
            print(f"  Result: {status} | Steps: {steps} | Reward: {total_reward:.1f}")
            print()

            # Brief pause between episodes
            time.sleep(2)

    except KeyboardInterrupt:
        print("\n[Play] Stopped by user")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch trained agent play PolyTrack")
    parser.add_argument("model", type=str, help="Path to trained model")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--slow", action="store_true", help="Slow down for visualization")
    
    args = parser.parse_args()
    play(args.model, args.config, args.slow)
