import torch
import torch.nn as nn
import torch.nn.functional as F

class StandardConvBackbone(nn.Module):
    """
    Standard 4-layer 2D Convolutional Backbone for Grid Observation.
    Input: (B, C, H, W) where C=3 (Agent, Obstacles, Goal)
    Output:
      - policy_logits: (B, 8)
      - state_value: (B, 1) in [-1, 1]
    """
    def __init__(self, in_channels=3, num_filters=16, num_layers=4, board_size=13):
        super().__init__()
        self.in_channels = in_channels
        self.num_filters = num_filters
        self.board_size = board_size
        
        layers = []
        layers.append(nn.Conv2d(in_channels, num_filters, kernel_size=3, padding=1))
        layers.append(nn.BatchNorm2d(num_filters))
        layers.append(nn.ReLU())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(num_filters))
            layers.append(nn.ReLU())
            
        self.features = nn.Sequential(*layers)
        
        # Spatial-Preserving Dual Heads
        spatial_dim = num_filters * 4 * 4 # 16 * 16 = 256
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        self.policy_head = nn.Sequential(
            self.spatial_pool,
            nn.Flatten(),
            nn.Linear(spatial_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 8)
        )
        
        self.value_head = nn.Sequential(
            self.spatial_pool,
            nn.Flatten(),
            nn.Linear(spatial_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x):
        feat = self.features(x)
        logits = self.policy_head(feat)
        value = self.value_head(feat)
        return logits, value

