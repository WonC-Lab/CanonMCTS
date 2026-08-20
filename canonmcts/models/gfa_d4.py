import torch
import torch.nn as nn
import torch.nn.functional as F

from ..groups.d4 import (
    ACTION_PERM,
    D4_INV,
    transform_tensor_torch
)
from .backbones import StandardConvBackbone

class GFAD4Net(nn.Module):
    """
    Standard Group Frame Averaging Network (8-view GFA Baseline).
    Requires 8 backbone forward evaluations per state:
        z(s) = 1/8 sum_{g in D4} rho_A(g)^-1 * z(g * s)
        V(s) = 1/8 sum_{g in D4} V(g * s)
    """
    def __init__(self, in_channels=3, num_filters=16, num_layers=4, board_size=13, backbone=None):
        super().__init__()
        if backbone is not None:
            self.backbone = backbone
        else:
            self.backbone = StandardConvBackbone(
                in_channels=in_channels,
                num_filters=num_filters,
                num_layers=num_layers,
                board_size=board_size
            )
        self.register_buffer("action_perm", torch.from_numpy(ACTION_PERM).long())
        self.register_buffer("d4_inv", torch.from_numpy(D4_INV).long())

    def forward(self, x):
        """
        Batched or single-state forward: (B, C, H, W).
        Evaluates 8 group-transformed views per state.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
            
        B, C, H, W = x.shape
        # Create 8-fold transformed batch: (8 * B, C, H, W)
        transformed_views = []
        for g in range(8):
            transformed_views.append(transform_tensor_torch(x, g))
            
        views_batch = torch.cat(transformed_views, dim=0) # (8*B, C, H, W)
        z_all, v_all = self.backbone(views_batch) # (8*B, 8), (8*B, 1)
        
        # Reshape to (8, B, ...)
        z_views = z_all.view(8, B, 8)
        v_views = v_all.view(8, B, 1)
        
        # Average over G with inverse action permutations
        z_avg = torch.zeros(B, 8, device=x.device, dtype=x.dtype)
        for g in range(8):
            g_inv = int(self.d4_inv[g].item())
            perm = self.action_perm[g_inv]
            z_avg = z_avg + z_views[g][:, perm]
        z_avg = z_avg / 8.0
        
        v_avg = v_views.mean(dim=0)
        return z_avg, v_avg
