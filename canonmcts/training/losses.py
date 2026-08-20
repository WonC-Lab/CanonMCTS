import torch
import torch.nn as nn
import torch.nn.functional as F

class AlphaZeroDistillationLoss(nn.Module):
    """
    Pure AlphaZero Policy-Value Distillation Loss:
        L(theta) = - sum_a pi_hat_t(a) * log pi_theta(a | s_t)
                   + lambda_V * (V_theta(s_t) - G_t)^2
                   - lambda_H * H(pi_theta(. | s_t))
    """
    def __init__(self, lambda_v=1.0, lambda_ent=0.01):
        super().__init__()
        self.lambda_v = lambda_v
        self.lambda_ent = lambda_ent

    def forward(self, logits, values, target_policies, target_returns):
        """
        logits: (B, 8)
        values: (B, 1) or (B,)
        target_policies: (B, 8) MCTS visit-count distributions
        target_returns: (B,) or (B, 1)
        """
        values = values.view(-1)
        target_returns = target_returns.view(-1)
        
        log_probs = F.log_softmax(logits, dim=-1)
        probs = F.softmax(logits, dim=-1)
        
        # Cross-entropy with soft MCTS visit targets
        policy_loss = -(target_policies * log_probs).sum(dim=-1).mean()
        
        # Value Mean Squared Error
        value_loss = F.mse_loss(values, target_returns)
        
        # Policy Entropy
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        
        total_loss = policy_loss + self.lambda_v * value_loss - self.lambda_ent * entropy
        
        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item()
        }
