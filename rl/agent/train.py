"""
Training script for the PolyTrack RL agent.

Uses Stable-Baselines3 PPO with the custom PolyTrack environment.
"""

import argparse
import os
import sys
from pathlib import Path

import yaml
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rl.env.polytrack_env import PolyTrackEnv
from rl.agent.network import PolyTrackPolicy


def load_config(config_path: str = None) -> dict:
    """Load training configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config" / "training_config.yaml"
    
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def make_env(config: dict, rank: int = 0):
    """Create a wrapped PolyTrack environment."""
    def _init():
        env_config = config["environment"]
        ws_url = f"ws://{env_config['ws_host']}:{env_config['ws_port'] + rank}"
        
        env = PolyTrackEnv(
            ws_url=ws_url,
            max_episode_steps=env_config["max_episode_steps"],
        )
        env = Monitor(env)
        return env
    
    return _init


def train(config_path: str = None, resume_from: str = None):
    """
    Main training function.
    
    Args:
        config_path: Path to training config YAML
        resume_from: Path to a saved model to resume training from
    """
    config = load_config(config_path)
    train_config = config["training"]
    
    # Create output directories
    log_dir = Path("rl/logs")
    model_dir = Path("rl/models")
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Create environment
    print("[Train] Creating environment...")
    env = DummyVecEnv([make_env(config)])
    
    # Load normalization stats if resuming
    norm_path = model_dir / "vec_normalize.pkl"
    if norm_path.exists():
        env = VecNormalize.load(str(norm_path), env)
        env.training = True
        env.norm_reward = True
        print(f"[Train] Loaded normalization stats from {norm_path}")
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Create evaluation environment
    eval_env = DummyVecEnv([make_env(config)])
    if norm_path.exists():
        eval_env = VecNormalize.load(str(norm_path), eval_env)
        eval_env.training = False
        eval_env.norm_reward = False
    else:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=train_config["save_freq"],
        save_path=str(model_dir),
        name_prefix="polytrack_ppo",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=train_config["eval_freq"],
        n_eval_episodes=5,
        deterministic=True,
    )

    callbacks = CallbackList([checkpoint_callback, eval_callback])

    # Create or load model
    if resume_from:
        print(f"[Train] Resuming from {resume_from}")
        model = PPO.load(
            resume_from,
            env=env,
            tensorboard_log=str(log_dir / "tensorboard"),
        )
    else:
        # Auto-resume from latest checkpoint if available
        latest_model = None
        if model_dir.exists():
            checkpoints = sorted(model_dir.glob("polytrack_ppo_*_steps.zip"))
            if checkpoints:
                latest_model = str(checkpoints[-1]).replace(".zip", "")
            elif (model_dir / "polytrack_ppo_final.zip").exists():
                latest_model = str(model_dir / "polytrack_ppo_final")
        
        if latest_model:
            print(f"[Train] Auto-resuming from {latest_model}")
            model = PPO.load(
                latest_model,
                env=env,
                tensorboard_log=str(log_dir / "tensorboard"),
            )
        else:
            print("[Train] Creating new PPO model...")
            model = PPO(
                policy=PolyTrackPolicy,
                env=env,
                learning_rate=train_config["learning_rate"],
                n_steps=train_config["n_steps"],
                batch_size=train_config["batch_size"],
                n_epochs=train_config["n_epochs"],
                gamma=train_config["gamma"],
                gae_lambda=train_config["gae_lambda"],
                clip_range=train_config["clip_range"],
                ent_coef=train_config["ent_coef"],
                vf_coef=train_config["vf_coef"],
                max_grad_norm=train_config["max_grad_norm"],
                tensorboard_log=str(log_dir / "tensorboard"),
                verbose=1,
            )

    # Train
    print(f"[Train] Starting training for {train_config['total_timesteps']} timesteps...")
    print(f"[Train] Logs: {log_dir}")
    print(f"[Train] Models: {model_dir}")
    print(f"[Train] TensorBoard: tensorboard --logdir {log_dir / 'tensorboard'}")
    
    try:
        model.learn(
            total_timesteps=train_config["total_timesteps"],
            callback=callbacks,
            log_interval=train_config["log_interval"],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[Train] Training interrupted by user")
    finally:
        # Save final model and normalization stats
        final_path = str(model_dir / "polytrack_ppo_final")
        model.save(final_path)
        env.save(str(model_dir / "vec_normalize.pkl"))
        print(f"[Train] Final model saved to {final_path}")

    env.close()
    eval_env.close()


def evaluate(model_path: str, config_path: str = None, n_episodes: int = 10):
    """
    Evaluate a trained model.
    
    Args:
        model_path: Path to the saved model
        config_path: Path to training config
        n_episodes: Number of episodes to evaluate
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

    episode_rewards = []
    episode_lengths = []
    checkpoints_reached = []

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += reward[0]
            steps += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        if info and len(info) > 0:
            checkpoints_reached.append(info[0].get("checkpoints_reached", 0))

        print(f"  Episode {ep + 1}: reward={total_reward:.1f}, "
              f"steps={steps}, checkpoints={checkpoints_reached[-1] if checkpoints_reached else 0}")

    print(f"\n[Eval] Results over {n_episodes} episodes:")
    print(f"  Mean reward: {np.mean(episode_rewards):.1f} ± {np.std(episode_rewards):.1f}")
    print(f"  Mean length: {np.mean(episode_lengths):.0f}")
    if checkpoints_reached:
        print(f"  Mean checkpoints: {np.mean(checkpoints_reached):.1f}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PolyTrack RL Agent")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Path to model to resume from")
    parser.add_argument("--evaluate", type=str, default=None, help="Path to model to evaluate")
    parser.add_argument("--episodes", type=int, default=10, help="Number of eval episodes")
    
    args = parser.parse_args()

    if args.evaluate:
        evaluate(args.evaluate, args.config, args.episodes)
    else:
        train(args.config, args.resume)
