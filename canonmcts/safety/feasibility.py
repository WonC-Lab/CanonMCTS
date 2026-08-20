import torch
import numpy as np

def apply_feasibility_shield(policy_probs, safe_actions):
    """
    Applies the hard 1-step safety mask:
        pi_safe(a | s) = (pi(a | s) * 1[a in A_safe]) / (sum_{b in A_safe} pi(b | s))
    policy_probs: np.ndarray or torch.Tensor of shape (8,) or (B, 8)
    safe_actions: list of valid action indices in [0..7]
    """
    if isinstance(policy_probs, np.ndarray):
        mask = np.zeros_like(policy_probs)
        mask[safe_actions] = 1.0
        masked = policy_probs * mask
        s = np.sum(masked)
        if s > 1e-8:
            return masked / s
        else:
            return mask / len(safe_actions)
    elif isinstance(policy_probs, torch.Tensor):
        mask = torch.zeros_like(policy_probs)
        mask[safe_actions] = 1.0
        masked = policy_probs * mask
        s = masked.sum()
        if s > 1e-8:
            return masked / s
        else:
            return mask / len(safe_actions)
    else:
        raise TypeError("Unsupported policy_probs type")
