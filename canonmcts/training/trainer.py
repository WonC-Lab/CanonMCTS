import torch
import torch.optim as optim
import numpy as np
import time

from .losses import AlphaZeroDistillationLoss
from .self_play import run_self_play_episode
from ..envs.grid_navigation import GridNavigationEnv

class CanonMCTSTrainer:
    """
    End-to-End Trainer for Orbit-Canonical MCTS (CanonMCTS).
    """
    def __init__(
        self,
        model,
        env,
        lr=0.002,
        gamma=0.95,
        num_mcts_sims=15,
        alpha_start=0.5,
        alpha_decay=0.97,
        alpha_min=0.0,
        batch_size=32,
        device="cpu"
    ):
        self.model = model.to(device)
        self.env = env
        self.gamma = gamma
        self.num_mcts_sims = num_mcts_sims
        self.alpha_heuristic = alpha_start
        self.alpha_decay = alpha_decay
        self.alpha_min = alpha_min
        self.batch_size = batch_size
        self.device = device
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = AlphaZeroDistillationLoss(lambda_v=1.0, lambda_ent=0.01)
        self.replay_buffer = []

    def train_epoch(self, num_episodes=5):
        """
        Executes self-play episodes and updates network weights via distillation.
        """
        self.model.eval()
        ep_successes = []
        ep_collisions = []
        
        for _ in range(num_episodes):
            traj = run_self_play_episode(
                self.model,
                self.env,
                num_mcts_sims=self.num_mcts_sims,
                alpha_heuristic=self.alpha_heuristic,
                gamma=self.gamma,
                device=self.device
            )
            ep_successes.append(1 if traj["success"] else 0)
            ep_collisions.append(1 if traj["collision"] else 0)
            
            for s, pi_tgt, ret in zip(traj["states"], traj["mcts_targets"], traj["returns"]):
                s_t = self.env.state_to_tensor(s) # (1, 3, H, W)
                self.replay_buffer.append((s_t, pi_tgt, ret))
                
        # Keep replay buffer bounded
        if len(self.replay_buffer) > 2000:
            self.replay_buffer = self.replay_buffer[-2000:]
            
        # Optimize on mini-batches
        self.model.train()
        losses = []
        if len(self.replay_buffer) >= self.batch_size:
            indices = np.random.choice(len(self.replay_buffer), size=self.batch_size, replace=False)
            batch_s = torch.cat([self.replay_buffer[i][0] for i in indices], dim=0).to(self.device)
            batch_pi = torch.tensor(np.array([self.replay_buffer[i][1] for i in indices]), dtype=torch.float32, device=self.device)
            batch_ret = torch.tensor(np.array([self.replay_buffer[i][2] for i in indices]), dtype=torch.float32, device=self.device)
            
            logits, vals = self.model(batch_s)
            loss_dict = self.loss_fn(logits, vals, batch_pi, batch_ret)
            
            self.optimizer.zero_grad()
            loss_dict["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(loss_dict["total_loss"].item())
            
        # Decay heuristic curriculum prior
        self.alpha_heuristic = max(self.alpha_heuristic * self.alpha_decay, self.alpha_min)
        
        return {
            "success_rate": float(np.mean(ep_successes)),
            "collision_rate": float(np.mean(ep_collisions)),
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "alpha": self.alpha_heuristic
        }
