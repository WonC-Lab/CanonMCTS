import numpy as np
import torch
import torch.nn.functional as F

from ..groups.d4 import (
    NUM_GROUP_ELEMENTS,
    ACTION_PERM,
    transform_tensor_torch
)

def measure_network_equivariance(model, states_tensor, device="cpu"):
    """
    Measures empirical equivariance and invariance error over a test batch:
        E_pi = 1 / (8 * B) sum_{i, g} || pi(g * s_i) - rho_A(g) pi(s_i) ||_1
        E_V  = 1 / (8 * B) sum_{i, g} | V(g * s_i) - V(s_i) |
    states_tensor: (B, C, H, W)
    """
    model.eval()
    states_tensor = states_tensor.to(device)
    B = states_tensor.shape[0]
    
    with torch.no_grad():
        base_logits, base_values = model(states_tensor)
        base_probs = F.softmax(base_logits, dim=-1).cpu().numpy() # (B, 8)
        base_vals = base_values.view(-1).cpu().numpy() # (B,)
        
    policy_errors = []
    value_errors = []
    
    for g in range(NUM_GROUP_ELEMENTS):
        g_states = transform_tensor_torch(states_tensor, g)
        with torch.no_grad():
            g_logits, g_values = model(g_states)
            g_probs = F.softmax(g_logits, dim=-1).cpu().numpy() # (B, 8)
            g_vals = g_values.view(-1).cpu().numpy() # (B,)
            
        for i in range(B):
            # Target policy under exact equivariance: pi(g * s)_{g * a} = pi(s)_a
            perm_g = ACTION_PERM[g]
            expected_g_probs = np.zeros(NUM_GROUP_ELEMENTS, dtype=np.float32)
            expected_g_probs[perm_g] = base_probs[i]
            
            # L1 error
            p_err = np.sum(np.abs(g_probs[i] - expected_g_probs))
            v_err = np.abs(g_vals[i] - base_vals[i])
            
            policy_errors.append(p_err)
            value_errors.append(v_err)
            
    return {
        "mean_policy_equiv_error": float(np.mean(policy_errors)),
        "max_policy_equiv_error": float(np.max(policy_errors)),
        "mean_value_invar_error": float(np.mean(value_errors)),
        "max_value_invar_error": float(np.max(value_errors))
    }
