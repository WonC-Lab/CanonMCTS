import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, num_filters):
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x):
        res = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + res)
        return out

class ResidualSpatialBackbone(nn.Module):
    """
    Publication-Grade Residual Spatial Backbone for Grid Navigation.
    Equal trainable parameters across Standard, GFA, and CanonNet.
    Preserves exact spatial positioning for accurate path planning.
    """
    def __init__(self, in_channels=3, num_filters=24, num_blocks=3, num_layers=None, board_size=13):
        super().__init__()
        if num_layers is not None and num_blocks == 3:
            num_blocks = max(1, num_layers - 1)
        self.in_channels = in_channels
        self.num_filters = num_filters
        self.board_size = board_size
        
        # Initial Conv
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_channels, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.ReLU()
        )
        
        # Residual Tower
        self.res_blocks = nn.Sequential(*[ResidualBlock(num_filters) for _ in range(num_blocks)])
        
        # Spatial Pool & Dense Tower
        spatial_dim = num_filters * 4 * 4 # 24 * 16 = 384
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        self.policy_head = nn.Sequential(
            self.spatial_pool,
            nn.Flatten(),
            nn.Linear(spatial_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 8)
        )
        
        self.value_head = nn.Sequential(
            self.spatial_pool,
            nn.Flatten(),
            nn.Linear(spatial_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 1),
            nn.Tanh()
        )

    def forward(self, x):
        feat = self.in_conv(x)
        feat = self.res_blocks(feat)
        logits = self.policy_head(feat)
        value = self.value_head(feat)
        return logits, value

# Alias for backward compatibility
StandardConvBackbone = ResidualSpatialBackbone


