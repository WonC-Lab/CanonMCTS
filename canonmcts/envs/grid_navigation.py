import numpy as np
import torch
import math
from ..groups.d4 import ACTION_VECTORS, transform_coord, transform_delta, NUM_ACTIONS

class GridNavigationEnv:
    """
    Exact Symmetric Grid Navigation Environment with 8-directional Action Space.
    - State: (agent_pos, obstacles, goal_pos, size)
    - Action Space: 0..7 (Up, Down, Left, Right, Up-Left, Up-Right, Down-Left, Down-Right)
    - Symmetry Compatible: T(g*s, g*a) = g*T(s, a) and R(g*s, g*a) = R(s, a).
    """
    def __init__(self, size=13, obstacles=None):
        self.size = size
        self.action_vectors = ACTION_VECTORS
        self.action_space_dim = NUM_ACTIONS
        self.start = (1, 1)
        self.goal = (size - 2, size - 2)
        
        if obstacles is not None:
            self.obstacles = frozenset(obstacles)
        elif size == 13:
            self.obstacles = frozenset({
                (3, 3), (3, 4), (3, 5),
                (5, 7), (6, 7), (7, 7),
                (9, 2), (9, 3), (9, 4),
                (8, 9), (9, 9), (10, 9)
            })
        else:
            self.obstacles = frozenset()
            
    def in_bounds(self, r, c):
        return 0 <= r < self.size and 0 <= c < self.size

    def step(self, state, action):
        """
        Deterministic state transition: T(s, a) -> next_state, reward, done, info.
        state: tuple (agent_pos, obstacles, goal_pos, size) or dict
        """
        agent_pos, obstacles, goal_pos, size = state
        dr, dc = self.action_vectors[action]
        nr, nc = agent_pos[0] + dr, agent_pos[1] + dc
        
        if not self.in_bounds(nr, nc):
            # Out of bounds collision: agent stays at edge and receives collision penalty
            next_state = (agent_pos, obstacles, goal_pos, size)
            reward = -1.0
            done = True
            info = {"collision": True, "success": False}
            return next_state, reward, done, info
            
        next_pos = (nr, nc)
        if next_pos in obstacles:
            next_state = (next_pos, obstacles, goal_pos, size)
            reward = -1.0
            done = True
            info = {"collision": True, "success": False}
            return next_state, reward, done, info
            
        if next_pos == goal_pos:
            next_state = (next_pos, obstacles, goal_pos, size)
            reward = 1.0
            done = True
            info = {"collision": False, "success": True}
            return next_state, reward, done, info
            
        next_state = (next_pos, obstacles, goal_pos, size)
        reward = -0.05 # step penalty
        done = False
        info = {"collision": False, "success": False}
        return next_state, reward, done, info

    def get_initial_state(self):
        return (self.start, self.obstacles, self.goal, self.size)

    def state_to_tensor(self, state):
        """
        Translates state to (1, 3, size, size) PyTorch FloatTensor.
        Channel 0: Agent (1.0 at agent_pos)
        Channel 1: Obstacles (1.0 at each obstacle)
        Channel 2: Goal (1.0 at goal_pos)
        """
        agent_pos, obstacles, goal_pos, size = state
        tensor = np.zeros((3, size, size), dtype=np.float32)
        if self.in_bounds(agent_pos[0], agent_pos[1]):
            tensor[0, agent_pos[0], agent_pos[1]] = 1.0
        for r, c in obstacles:
            if self.in_bounds(r, c):
                tensor[1, r, c] = 1.0
        if self.in_bounds(goal_pos[0], goal_pos[1]):
            tensor[2, goal_pos[0], goal_pos[1]] = 1.0
        return torch.from_numpy(tensor).unsqueeze(0)

    def state_to_numpy(self, state):
        agent_pos, obstacles, goal_pos, size = state
        tensor = np.zeros((3, size, size), dtype=np.float32)
        if self.in_bounds(agent_pos[0], agent_pos[1]):
            tensor[0, agent_pos[0], agent_pos[1]] = 1.0
        for r, c in obstacles:
            if self.in_bounds(r, c):
                tensor[1, r, c] = 1.0
        if self.in_bounds(goal_pos[0], goal_pos[1]):
            tensor[2, goal_pos[0], goal_pos[1]] = 1.0
        return tensor

    def get_safe_actions(self, state):
        """
        Exact 1-step feasibility shield:
        A_safe(s) = {a : T(s, a) is inside grid and not occupied by obstacle}
        """
        agent_pos, obstacles, goal_pos, size = state
        safe = []
        for a, (dr, dc) in enumerate(self.action_vectors):
            nr, nc = agent_pos[0] + dr, agent_pos[1] + dc
            if self.in_bounds(nr, nc) and (nr, nc) not in obstacles:
                safe.append(a)
        return safe if len(safe) > 0 else [0] # fallback

    def transform_state(self, state, g):
        """
        Transforms state under D4 group element g: g * s.
        """
        agent_pos, obstacles, goal_pos, size = state
        new_agent = transform_coord(agent_pos[0], agent_pos[1], size, g)
        new_goal = transform_coord(goal_pos[0], goal_pos[1], size, g)
        new_obs = frozenset({transform_coord(r, c, size, g) for r, c in obstacles})
        return (new_agent, new_obs, new_goal, size)
