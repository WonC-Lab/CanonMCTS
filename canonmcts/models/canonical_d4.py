import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from ..groups.d4 import (
    ACTION_PERM,
    D4_INV,
    canonicalize_state,
    transform_tensor_torch
)
from .backbones import StandardConvBackbone

class CanonicalD4Net(nn.Module):
    """
    Stabilizer-Aware Orbit-Canonical Policy-Value Network (CanonNet).
    
    Guarantees exact D4-equivariance using exactly ONE backbone forward pass
    per state by evaluating on the canonical representative c(s) = kappa(s) * s,
    projecting logits over the stabilizer subgroup Stab(c(s)), and lifting
    back to the original orientation:
        z(s) = rho_A(kappa(s))^-1 * [ 1/|H_s| sum_{h in H_s} rho_A(h)^-1 * z(c(s)) ]
        V(s) = V(c(s))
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
        # Precompute torch permutation tensors on CPU/device on demand
        self.register_buffer("action_perm", torch.from_numpy(ACTION_PERM).long())
        self.register_buffer("d4_inv", torch.from_numpy(D4_INV).long())

    def forward_canonical_single(self, state_tensor):
        """
        Evaluates a single state tensor (C, H, W) or (1, C, H, W).
        Returns:
            logits: (1, 8) exactly equivariant
            value: (1, 1) exactly invariant
        """
        if state_tensor.dim() == 4:
            state_tensor = state_tensor.squeeze(0)
            
        state_np = state_tensor.cpu().numpy()
        canon_np, kappa, stabilizer = canonicalize_state(state_np)
        
        canon_tensor = torch.from_numpy(canon_np).unsqueeze(0).to(state_tensor.device)
        if canon_tensor.dtype != state_tensor.dtype:
            canon_tensor = canon_tensor.to(state_tensor.dtype)
            
        # 1 Single backbone forward evaluation!
        z_raw, v_raw = self.backbone(canon_tensor) # (1, 8), (1, 1)
        z_raw = z_raw.squeeze(0) # (8,)
        
        # Stabilizer projection on logits (zero extra CNN evaluations)
        z_proj = torch.zeros_like(z_raw)
        for h in stabilizer:
            perm_h = self.action_perm[h]
            z_proj = z_proj + z_raw[perm_h]
        z_proj = z_proj / len(stabilizer)
        
        # Lift back to original orientation: s = kappa^-1 * c ==> z(s) = z_proj[ACTION_PERM[kappa]]
        perm_kappa = self.action_perm[kappa]
        z_final = z_proj[perm_kappa].unsqueeze(0) # (1, 8)
        
        return z_final, v_raw

    def forward(self, x):
        """
        Batched exact equivariant forward.
        Evaluates 1 canonical view per state through the CNN backbone (1x CNN forward per state).
        """
        if x.dim() == 3:
            return self.forward_canonical_single(x)
            
        B = x.shape[0]
        if B == 1:
            return self.forward_canonical_single(x[0])
            
        canon_tensors = []
        kappas = []
        stabilizers = []
        
        x_np = x.detach().cpu().numpy()
        for i in range(B):
            canon_np, kappa, stab = canonicalize_state(x_np[i])
            canon_tensors.append(torch.from_numpy(canon_np))
            kappas.append(kappa)
            stabilizers.append(stab)
            
        batch_canon = torch.stack(canon_tensors, dim=0).to(device=x.device, dtype=x.dtype)
        # SINGLE CNN forward pass on canonical batch (1x CNN cost)
        z_raw_batch, v_raw_batch = self.backbone(batch_canon) # (B, 8), (B, 1)
        
        z_final_list = []
        for i in range(B):
            z_raw = z_raw_batch[i]
            stab = stabilizers[i]
            z_proj = torch.zeros_like(z_raw)
            for h in stab:
                perm_h = self.action_perm[h]
                z_proj = z_proj + z_raw[perm_h]
            z_proj = z_proj / len(stab)
            
            perm_kappa = self.action_perm[kappas[i]]
            z_final_list.append(z_proj[perm_kappa])
            
        z_final_batch = torch.stack(z_final_list, dim=0)
        return z_final_batch, v_raw_batch
