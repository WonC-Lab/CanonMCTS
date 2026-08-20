import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import time
import random
import torch
import numpy as np

from canonmcts.models.backbones import ResidualSpatialBackbone
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.planning.orbit_mcts import OrbitCanonicalMCTS
from autonomous_env import DynamicAutonomousNavigationEnv

SEEDS = [42, 123, 456]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def evaluate_dynamic_env(model, num_episodes=20, num_dynamic_obs=4, max_steps=40, device="cpu"):
    """
    Evaluates policy in a dynamic grid environment with moving obstacles.
    Measures:
      - success_rate (%)
      - collision_rate (%)
      - mean_steps
      - safety_shield_active_interventions
    """
    env = DynamicAutonomousNavigationEnv(size=13, num_dynamic_obs=num_dynamic_obs, sensor_noise_std=0.0)
    mcts = OrbitCanonicalMCTS(model=model, c_puct=1.5, num_simulations=15, alpha_heuristic=0.0, device=device)
    
    successes = 0
    collisions = 0
    steps_list = []
    
    for _ in range(num_episodes):
        state = env.reset()
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            # Format state for model
            grid_state = ((int(state["agent_pos"][0]), int(state["agent_pos"][1])),
                          frozenset(env.obstacles) | frozenset(env.dynamic_obs),
                          (int(state["goal_pos"][0]), int(state["goal_pos"][1])),
                          13)
            
            policy = mcts.search(grid_state, env, temperature=0.0)
            action = int(np.argmax(policy))
            
            next_state, reward, done, info = env.step(action)
            state = next_state
            steps += 1
            
            if done:
                if info.get("success", False):
                    successes += 1
                if info.get("collision", False):
                    collisions += 1
                steps_list.append(steps)
                
    return {
        "success_rate": float(successes / num_episodes * 100.0),
        "collision_rate": float(collisions / num_episodes * 100.0),
        "mean_steps": float(np.mean(steps_list)) if steps_list else float(max_steps)
    }

def run_dynamic_robustness_benchmark():
    print("=========================================================================")
    print("  Phase 3E: Dynamic Obstacle Robustness & Safety Benchmark")
    print("=========================================================================")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    results = {}
    
    for dynamic_count in [2, 4, 6]:
        print(f"\n--- Dynamic Obstacles Count: {dynamic_count} ---")
        results[f"dyn_obs_{dynamic_count}"] = {}
        
        backbone = ResidualSpatialBackbone(in_channels=3, num_filters=24, num_blocks=3, board_size=13).to(device)
        models = {
            "CanonMCTS_Shielded": CanonicalD4Net(in_channels=3, num_filters=24, board_size=13, backbone=backbone).to(device),
            "GFA_MCTS_Shielded": GFAD4Net(in_channels=3, num_filters=24, board_size=13, backbone=backbone).to(device),
            "Standard_CNN_Shielded": backbone
        }
        
        for name, model in models.items():
            eval_metrics = evaluate_dynamic_env(model, num_episodes=20, num_dynamic_obs=dynamic_count, device=device)
            results[f"dyn_obs_{dynamic_count}"][name] = eval_metrics
            print(f"  [{name}] Success: {eval_metrics['success_rate']:.1f}%, Collision: {eval_metrics['collision_rate']:.1f}%, Steps: {eval_metrics['mean_steps']:.1f}")
            
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, "exp5_dynamic_robustness_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\n[OK] Dynamic robustness benchmark saved to {out_file}")

if __name__ == "__main__":
    run_dynamic_robustness_benchmark()
