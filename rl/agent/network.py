"""
Neural Network Architecture for PolyTrack RL Agent.

Uses an Actor-Critic architecture with separate policy (actor) and
value (critic) networks, suitable for PPO training.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Type

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces


class PolyTrackFeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor that processes the PolyTrack observation.
    
    Splits the observation into semantic groups and processes them
    with separate sub-networks before concatenating.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)

        # Observation breakdown:
        # [0:3]   position (3)
        # [3:6]   velocity (3)
        # [6:10]  quaternion (4)
        # [10:11] speed (1)
        # [11:15] wheel_contact (4)
        # [15:19] wheel_skid (4)
        # [19:22] checkpoint_direction (3)
        # [22:23] checkpoint_distance (1)

        # Spatial features (position + velocity + quaternion = 10)
        self.spatial_net = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        # Dynamics features (speed + wheel_contact + wheel_skid = 9)
        self.dynamics_net = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )

        # Navigation features (checkpoint_direction + checkpoint_distance = 4)
        self.navigation_net = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )

        # Combine all features
        combined_dim = 32 + 32 + 16  # 80
        self.combine_net = nn.Sequential(
            nn.Linear(combined_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Split observation into semantic groups
        spatial = observations[:, :10]      # position + velocity + quaternion
        dynamics = observations[:, 10:19]   # speed + wheel_contact + wheel_skid
        navigation = observations[:, 19:23] # checkpoint_dir + checkpoint_dist

        # Process each group
        spatial_features = self.spatial_net(spatial)
        dynamics_features = self.dynamics_net(dynamics)
        navigation_features = self.navigation_net(navigation)

        # Concatenate and combine
        combined = torch.cat([spatial_features, dynamics_features, navigation_features], dim=1)
        return self.combine_net(combined)


class PolyTrackPolicy(ActorCriticPolicy):
    """
    Custom Actor-Critic policy for PolyTrack.
    
    Uses the custom feature extractor and separate actor/critic heads.
    """

    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = PolyTrackFeatureExtractor
        kwargs["features_extractor_kwargs"] = {"features_dim": 128}
        kwargs["net_arch"] = dict(pi=[256, 128], vf=[256, 128])
        kwargs["activation_fn"] = nn.ReLU
        super().__init__(*args, **kwargs)
