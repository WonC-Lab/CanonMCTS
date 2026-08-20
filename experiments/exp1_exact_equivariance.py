import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import torch
import numpy as np

from canonmcts.models.backbones import StandardConvBackbone
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.evaluation.equivariance import measure_network_equivariance

def run_experiment_1():
    print("=== Experiment 1: Exact Numerical Equivariance & Invariance Verification ===")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Create a shared backbone
    shared_backbone = StandardConvBackbone(in_channels=3, num_filters=16, num_layers=4, board_size=13).to(device)
    
    models = {
        "Standard CNN (Non-Equivariant)": shared_backbone,
        "Group Frame Averaging (8-View GFA)": GFAD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13, backbone=shared_backbone).to(device),
        "CanonNet (1-Forward Stabilizer-Aware)": CanonicalD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13, backbone=shared_backbone).to(device),
    }
    
    # Generate 50 test states across different positions and random obstacles
    env = GridNavigationEnv(size=13)
    test_states = []
    for r in range(1, 12):
        for c in range(1, 12):
            if (r, c) not in env.obstacles:
                s = ((r, c), env.obstacles, env.goal, 13)
                test_states.append(env.state_to_tensor(s))
                if len(test_states) >= 50:
                    break
        if len(test_states) >= 50:
            break
            
    batch_tensors = torch.cat(test_states, dim=0).to(device)
    print(f"Evaluating across {batch_tensors.shape[0]} test states and 8 D4 transformations (Total {batch_tensors.shape[0] * 8} evaluations)...")
    
    results = {}
    for name, model in models.items():
        metrics = measure_network_equivariance(model, batch_tensors, device=device)
        results[name] = metrics
        print(f"\n[{name}]")
        print(f"  Policy Equivariance Error (L1): Mean = {metrics['mean_policy_equiv_error']:.2e}, Max = {metrics['max_policy_equiv_error']:.2e}")
        print(f"  Value Invariance Error (Abs):   Mean = {metrics['mean_value_invar_error']:.2e}, Max = {metrics['max_value_invar_error']:.2e}")
        
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, "exp1_equivariance_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\n[OK] Results saved to {out_file}")

if __name__ == "__main__":
    run_experiment_1()
