import numpy as np
import torch
import math

class AutonomousNavigationEnv:
    """
    Symmetric 13x13 Grid Map Navigation Environment.
    - Start point: (1, 1)
    - Goal point: (11, 11)
    - Obstacles: Distributed statically across the grid.
    - Actions: 8-directional movement.
    """
    def __init__(self, size=13):
        self.size = size
        # Define 8 moves: Up, Down, Left, Right, Up-Left, Up-Right, Down-Left, Down-Right
        self.action_vectors = [
            (-1, 0),  # 0: Up
            (1, 0),   # 1: Down
            (0, -1),  # 2: Left
            (0, 1),   # 3: Right
            (-1, -1), # 4: Up-Left
            (-1, 1),  # 5: Up-Right
            (1, -1),  # 6: Down-Left
            (1, 1)    # 7: Down-Right
        ]
        
        self.start = (1, 1)
        self.goal = (size - 2, size - 2)
        
        # Static obstacles coordinates (canonical setup for size=13)
        if size == 13:
            self.obstacles = {
                (3, 3), (3, 4), (3, 5),
                (5, 7), (6, 7), (7, 7),
                (9, 2), (9, 3), (9, 4),
                (8, 9), (9, 9), (10, 9)
            }
        else:
            self.obstacles = set()
            
        # Keep a copy of the canonical obstacles for evaluation/generalization tests
        self._canonical_obstacles = frozenset(self.obstacles)

    def randomize_obstacles(self, n_obstacles=12, rng=None):
        """
        Randomly places n_obstacles on the grid while guaranteeing a valid
        BFS path exists from start to goal. Safe zones (2-cell radius around
        start and goal) are never blocked.

        Args:
            n_obstacles: Number of obstacles to place (default 12, same as canonical).
            rng: Optional numpy RandomState for reproducibility.
        """
        if rng is None:
            rng = np.random
        safe = set()
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = self.start[0] + dr, self.start[1] + dc
                if 0 <= r < self.size and 0 <= c < self.size:
                    safe.add((r, c))
                r, c = self.goal[0] + dr, self.goal[1] + dc
                if 0 <= r < self.size and 0 <= c < self.size:
                    safe.add((r, c))

        candidates = [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in safe
        ]

        for _ in range(200):          # up to 200 retries
            chosen = rng.choice(len(candidates), size=min(n_obstacles, len(candidates)),
                                replace=False)
            obs = {candidates[i] for i in chosen}
            if self._bfs_path_exists(obs):
                self.obstacles = obs
                return
        # Fallback: use canonical obstacles if random placement keeps failing
        self.obstacles = set(self._canonical_obstacles)

    def _bfs_path_exists(self, obstacles):
        """Returns True if a valid 8-directional path exists from start to goal."""
        from collections import deque
        visited = set()
        queue = deque([self.start])
        visited.add(self.start)
        while queue:
            r, c = queue.popleft()
            if (r, c) == self.goal:
                return True
            for dr, dc in self.action_vectors:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.size and 0 <= nc < self.size
                        and (nr, nc) not in obstacles
                        and (nr, nc) not in visited):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return False

    def reset_canonical_obstacles(self):
        """Restores the original static obstacle layout (used for evaluation)."""
        self.obstacles = set(self._canonical_obstacles)

    def generate_initial_state(self):
        """
        Generates clean initial state grid.
        - Agent = 1, Goal = 2, Obstacle = 3, Empty = 0
        """
        grid = np.zeros((self.size, self.size), dtype=np.int32)
        for r, c in self.obstacles:
            grid[r, c] = 3
        grid[self.goal[0], self.goal[1]] = 2
        grid[self.start[0], self.start[1]] = 1
        return grid.tolist()

    def get_agent_pos(self, state):
        """Finds agent's coordinate (r, c) on the grid."""
        for r in range(self.size):
            for c in range(self.size):
                if state[r][c] == 1:
                    return r, c
        return self.start # fallback

    def clone_state(self, state):
        return [row[:] for row in state]

    def in_bounds(self, r, c):
        return 0 <= r < self.size and 0 <= c < self.size

    def step(self, state, action, turn=1):
        """
        Executes agent movement.
        MCTS interface expects (state, action, turn) and returns (next_state, next_turn).
        For single-agent navigation, we keep turn = 1.
        """
        next_state = self.clone_state(state)
        r, c = self.get_agent_pos(next_state)
        
        dr, dc = self.action_vectors[action]
        nr, nc = r + dr, c + dc

        # Remove old agent position
        next_state[r][c] = 0
        # Re-draw Goal or Obstacles if agent left that spot
        if (r, c) == self.goal:
            next_state[r][c] = 2
        elif (r, c) in self.obstacles:
            next_state[r][c] = 3

        # Place agent at new position if in bounds
        if self.in_bounds(nr, nc):
            next_state[nr][nc] = 1
            
        return next_state, 1

    def check_game_over(self, state, turn=1):
        """
        Checks terminal states.
        Returns: (is_over, winner)
        - winner = 1: Reached Goal (Success)
        - winner = 2: Collided with Obstacles / Out of Bounds (Failure)
        """
        r, c = self.get_agent_pos(state)
        
        # Success check
        if (r, c) == self.goal:
            return True, 1

        # Collision check (if agent position overlaps with obstacle)
        if (r, c) in self.obstacles:
            return True, 2

        # Check if agent is missing (implies walked out of bounds)
        found_agent = False
        for row in state:
            if 1 in row:
                found_agent = True; break
        if not found_agent:
            return True, 2

        return False, None

    def get_valid_actions(self, state, turn=1):
        """Returns valid action indices that keep agent inside the grid."""
        r, c = self.get_agent_pos(state)
        valid = []
        for i, (dr, dc) in enumerate(self.action_vectors):
            nr, nc = r + dr, c + dc
            if self.in_bounds(nr, nc):
                valid.append(i)
        return valid

    def state_to_tensor(self, state, turn=1):
        """
        Translates state grid into (1, 3, size, size) PyTorch Tensor.
        - Channel 0: Agent position
        - Channel 1: Obstacles positions
        - Channel 2: Goal position
        """
        board = np.array(state)
        ch0 = (board == 1).astype(np.float32)
        ch1 = (board == 3).astype(np.float32)
        ch2 = (board == 2).astype(np.float32)
        return torch.tensor(np.stack([ch0, ch1, ch2], axis=0)).unsqueeze(0)

    def get_heuristic_policy(self, state):
        """
        Generates a heuristic target policy (probability distribution over 8 actions).
        Heuristic: Prefers moves that reduce Euclidean distance to the Goal without hitting obstacles.
        """
        r, c = self.get_agent_pos(state)
        gr, gc = self.goal
        
        scores = []
        for i, (dr, dc) in enumerate(self.action_vectors):
            nr, nc = r + dr, c + dc
            if not self.in_bounds(nr, nc) or (nr, nc) in self.obstacles:
                # Assign extremely low score to collisions/out-of-bounds
                scores.append(-9999.0)
            else:
                # Calculate negative distance (closer is better)
                dist = math.sqrt((nr - gr)**2 + (nc - gc)**2)
                scores.append(-dist)
                
        # Apply Softmax to convert scores to probability distribution
        scores = np.array(scores)
        exp_s = np.exp(scores - np.max(scores))
        probs = exp_s / np.sum(exp_s)
        return probs


class DynamicAutonomousNavigationEnv(AutonomousNavigationEnv):
    """
    Dynamic Navigation Environment with moving obstacles and static clutter.
    - Static obstacles: fixed barriers
    - Dynamic obstacles: patrolling/moving obstacles that step every environment turn
    """
    def __init__(self, size=13, num_dynamic_obstacles=3):
        super().__init__(size=size)
        self.num_dynamic_obstacles = num_dynamic_obstacles
        self.dynamic_obstacles = [] # list of dicts: {'pos': (r, c), 'path': [(r, c), ...], 'idx': 0, 'dir': 1}
        self.init_dynamic_obstacles()

    def init_dynamic_obstacles(self):
        """Initializes patrolling dynamic obstacles with predictable patrol routes."""
        self.dynamic_obstacles = []
        if self.size == 13:
            # Preset patrol routes in free lanes
            routes = [
                [(4, 2), (4, 3), (4, 4), (4, 5), (4, 6)],
                [(6, 8), (6, 9), (6, 10)],
                [(2, 7), (2, 8), (2, 9), (2, 10)]
            ]
            for i in range(min(self.num_dynamic_obstacles, len(routes))):
                route = routes[i]
                self.dynamic_obstacles.append({
                    'pos': route[0],
                    'path': route,
                    'idx': 0,
                    'dir': 1
                })
        else:
            # Procedural dynamic routes for arbitrary sizes
            for k in range(self.num_dynamic_obstacles):
                r = int(self.size * (k + 1) / (self.num_dynamic_obstacles + 1))
                route = [(r, c) for c in range(2, self.size - 2, 2) if (r, c) not in self.obstacles and (r, c) != self.start and (r, c) != self.goal]
                if len(route) >= 2:
                    self.dynamic_obstacles.append({
                        'pos': route[0],
                        'path': route,
                        'idx': 0,
                        'dir': 1
                    })

    def get_all_obstacle_positions(self):
        """Returns union of static and dynamic obstacle coordinates."""
        obs = set(self.obstacles)
        for dyn in self.dynamic_obstacles:
            obs.add(dyn['pos'])
        return obs

    def step_dynamic_obstacles(self):
        """Advance dynamic obstacles along their patrol routes."""
        for dyn in self.dynamic_obstacles:
            path = dyn['path']
            if len(path) <= 1:
                continue
            idx = dyn['idx'] + dyn['dir']
            if idx >= len(path):
                idx = len(path) - 2
                dyn['dir'] = -1
            elif idx < 0:
                idx = 1
                dyn['dir'] = 1
            dyn['idx'] = idx
            dyn['pos'] = path[idx]

    def generate_initial_state(self):
        grid = np.zeros((self.size, self.size), dtype=np.int32)
        for r, c in self.get_all_obstacle_positions():
            grid[r, c] = 3
        grid[self.goal[0], self.goal[1]] = 2
        grid[self.start[0], self.start[1]] = 1
        return grid.tolist()

    def step(self, state, action, turn=1):
        """
        Agent moves first, then dynamic obstacles update.
        """
        next_state, _ = super().step(state, action, turn)
        # Advance dynamic obstacles
        self.step_dynamic_obstacles()
        
        # Redraw dynamic obstacles on grid
        r_agent, c_agent = self.get_agent_pos(next_state)
        # Clear previous obstacles on grid (preserving static ones)
        for r in range(self.size):
            for c in range(self.size):
                if next_state[r][c] == 3 and (r, c) not in self.obstacles:
                    next_state[r][c] = 0
                    
        # Overlay all current obstacles
        for r, c in self.get_all_obstacle_positions():
            if (r, c) == (r_agent, c_agent):
                next_state[r][c] = 3 # collision
            else:
                next_state[r][c] = 3
                
        # Preserve goal and agent markers
        if (self.goal[0], self.goal[1]) != (r_agent, c_agent):
            next_state[self.goal[0]][self.goal[1]] = 2
        next_state[r_agent][c_agent] = 1
        return next_state, 1

    def check_game_over(self, state, turn=1):
        r, c = self.get_agent_pos(state)
        if (r, c) == self.goal:
            return True, 1
        if (r, c) in self.get_all_obstacle_positions():
            return True, 2
        found_agent = any(1 in row for row in state)
        if not found_agent:
            return True, 2
        return False, None

