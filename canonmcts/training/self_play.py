import numpy as np
import torch
from ..planning.orbit_mcts import OrbitCanonicalMCTS

def run_self_play_episode(model, env, num_mcts_sims=15, alpha_heuristic=0.0, max_steps=40, gamma=0.95, device="cpu"):
    """
    Executes a single self-play episode using MCTS lookahead policy improvement.
    Records trajectory buffer of (state_tensor, mcts_target_policy, return_G).
    """
    mcts = OrbitCanonicalMCTS(
        model=model,
        c_puct=1.5,
        num_simulations=num_mcts_sims,
        alpha_heuristic=alpha_heuristic,
        device=device
    )
    
    state = env.get_initial_state()
    done = False
    step = 0
    
    states = []
    mcts_targets = []
    rewards = []
    
    while not done and step < max_steps:
        # Generate MCTS visit-count target
        target_policy = mcts.search(state, env, temperature=1.0)
        
        # Sample action according to MCTS target policy
        action = int(np.random.choice(len(target_policy), p=target_policy))
        
        # Save state and target
        states.append(state)
        mcts_targets.append(target_policy)
        
        next_state, reward, done, info = env.step(state, action)
        rewards.append(reward)
        state = next_state
        step += 1

    # Compute discounted returns G_t = sum_{k >= t} gamma^(k-t) R_k
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
        
    return {
        "states": states,
        "mcts_targets": mcts_targets,
        "returns": returns,
        "steps": step,
        "success": bool(rewards and rewards[-1] == 1.0),
        "collision": bool(rewards and rewards[-1] == -1.0)
    }
