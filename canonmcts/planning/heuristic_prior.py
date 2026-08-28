import numpy as np
import math
from ..groups.d4 import NUM_ACTIONS

class GeometricHeuristicPrior:
    """
    Equivariant Local Geometric Potential Prior:
        P_H(a | s) proportional to exp(-lambda * dist(T(s, a), goal))
    Preserves exact D4-equivariance because Euclidean distance is invariant under D4:
        d(g*x, g*y) = d(x, y) ==> P_H(g*a | g*s) = P_H(a | s).
    """
    def __init__(self, temperature=1.0, tau=None):
        self.temperature = tau if tau is not None else temperature

    def compute_prior(self, state, env):
        agent_pos, obstacles, goal_pos, size = state
        gr, gc = goal_pos
        
        scores = []
        for a, (dr, dc) in enumerate(env.action_vectors):
            nr, nc = agent_pos[0] + dr, agent_pos[1] + dc
            if not env.in_bounds(nr, nc) or (nr, nc) in obstacles:
                scores.append(-999.0)
            else:
                dist = math.sqrt((nr - gr)**2 + (nc - gc)**2)
                scores.append(-dist / max(self.temperature, 1e-4))
                
        scores = np.array(scores, dtype=np.float32)
        exp_s = np.exp(scores - np.max(scores))
        probs = exp_s / np.sum(exp_s)
        return probs

    def get_mixed_prior(self, neural_policy, state, env, alpha=0.0):
        """
        Combines neural policy with heuristic curriculum prior:
            P_t(a | s) = (1 - alpha) * pi_theta(a | s) + alpha * P_H(a | s)
        """
        if alpha <= 1e-6:
            return neural_policy
        p_h = self.compute_prior(state, env)
        mixed = (1.0 - alpha) * neural_policy + alpha * p_h
        return mixed / np.sum(mixed)

# Alias for curriculum terminology
GeometricCurriculumPrior = GeometricHeuristicPrior
