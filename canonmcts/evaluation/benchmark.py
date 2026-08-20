import numpy as np
import torch
import time
import math

from ..groups.d4 import transform_coord
from ..planning.orbit_mcts import OrbitCanonicalMCTS

def compute_shortest_path_length(env, start_pos, goal_pos, obstacles):
    """Computes optimal BFS path length from start to goal."""
    from collections import deque
    queue = deque([(start_pos, 0)])
    visited = {start_pos}
    
    while queue:
        pos, d = queue.popleft()
        if pos == goal_pos:
            return d
        for dr, dc in env.action_vectors:
            nr, nc = pos[0] + dr, pos[1] + dc
            if env.in_bounds(nr, nc) and (nr, nc) not in obstacles and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(((nr, nc), d + 1))
    return 1 # fallback

def evaluate_model_on_maps(model, env, num_eval_episodes=25, num_mcts_sims=15, alpha_heuristic=0.0, max_steps=40, device="cpu"):
    """
    Evaluates policy in environment using MCTS greedy selection (temperature=0).
    Computes:
      - success_rate (%)
      - spl (Success weighted by Path Length)
      - mean_path_length
      - collisions_count
      - latencies (ms)
    """
    mcts = OrbitCanonicalMCTS(
        model=model,
        c_puct=1.5,
        num_simulations=num_mcts_sims,
        alpha_heuristic=alpha_heuristic,
        device=device
    )
    
    successes = 0
    collisions = 0
    spl_scores = []
    path_lengths = []
    latencies = []
    
    for _ in range(num_eval_episodes):
        state = env.get_initial_state()
        agent_pos, obstacles, goal_pos, size = state
        opt_len = compute_shortest_path_length(env, agent_pos, goal_pos, obstacles)
        
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            t0 = time.perf_counter()
            policy = mcts.search(state, env, temperature=0.0)
            action = int(np.argmax(policy))
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0) # ms
            
            next_state, reward, done, info = env.step(state, action)
            state = next_state
            steps += 1
            
            if done:
                if info["success"]:
                    successes += 1
                    spl_scores.append(opt_len / max(steps, opt_len))
                else:
                    spl_scores.append(0.0)
                if info["collision"]:
                    collisions += 1
                path_lengths.append(steps)
                
    return {
        "success_rate": float(successes / num_eval_episodes * 100.0),
        "spl": float(np.mean(spl_scores)) if spl_scores else 0.0,
        "mean_steps": float(np.mean(path_lengths)) if path_lengths else float(max_steps),
        "collisions_rate": float(collisions / num_eval_episodes),
        "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
        "latency_median_ms": float(np.median(latencies)) if latencies else 0.0,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0
    }
