import torch
import numpy as np

def get_safe_actions(state, env):
    """
    Returns list of action indices a in {0..7} such that
    T(s, a) is in bounds and not occupied by a static obstacle.
    """
    return env.get_safe_actions(state)

def get_safe_action_mask(state, env):
    """
    Returns boolean array of shape (8,) where True indicates a feasible action.
    """
    safe_actions = get_safe_actions(state, env)
    mask = np.zeros(8, dtype=bool)
    mask[safe_actions] = True
    return mask

def apply_feasibility_shield(policy_probs, safe_actions):
    """
    Applies the hard 1-step feasibility mask (Proposition 6 & 7):
        pi_safe(a | s) = (pi(a | s) * 1[a in A_safe]) / (sum_{b in A_safe} pi(b | s))
    policy_probs: np.ndarray or torch.Tensor of shape (8,) or (B, 8)
    safe_actions: list of valid action indices in [0..7]
    """
    if len(safe_actions) == 0:
        # Fallback: all actions
        safe_actions = list(range(8))
        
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
