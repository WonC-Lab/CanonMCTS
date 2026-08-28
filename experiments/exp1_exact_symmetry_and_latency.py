import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import csv
import time
import yaml
import numpy as np
import torch
import torch.nn.functional as F

from canonmcts.models.backbones import ResidualSpatialBackbone
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.evaluation.equivariance import measure_network_equivariance

def load_protocol():
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "protocol_v1.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

def run_experiment_1():
    print("=" * 75)
    print("  EXPERIMENT 1: Exact Symmetry Verification & Compute Latency Benchmark")
    print("=" * 75)
    
    cfg = load_protocol()
    device_str = cfg.get("experiment", {}).get("device", "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)
    print(f"  Target Device : {device}")
    
    torch.manual_seed(42)
    np.random.seed(42)
    
    num_filters = cfg.get("network", {}).get("num_filters", 24)
    num_blocks = cfg.get("network", {}).get("num_blocks", 3)
    board_size = cfg.get("environment", {}).get("default_size", 13)
    
    # 1. Instantiate matched models
    backbone_std = ResidualSpatialBackbone(in_channels=3, num_filters=num_filters, num_blocks=num_blocks, board_size=board_size).to(device)
    backbone_gfa = ResidualSpatialBackbone(in_channels=3, num_filters=num_filters, num_blocks=num_blocks, board_size=board_size).to(device)
    backbone_canon = ResidualSpatialBackbone(in_channels=3, num_filters=num_filters, num_blocks=num_blocks, board_size=board_size).to(device)
    
    models = {
        "Standard CNN": backbone_std,
        "GFA (8-View Baseline)": GFAD4Net(in_channels=3, backbone=backbone_gfa).to(device),
        "CanonNet (Ours)": CanonicalD4Net(in_channels=3, backbone=backbone_canon).to(device),
    }
    
    # 2. Parameter counts and backbone input samples
    backbone_samples_map = {
        "Standard CNN": 1,
        "GFA (8-View Baseline)": 8,
        "CanonNet (Ours)": 1,
    }
    
    # 3. Equivariance / Invariance evaluation on 50 test states (including non-trivial stabilizer states)
    env = GridNavigationEnv(size=board_size)
    test_states = []
    
    # Add symmetric state with stabilizer
    sym_obs = {(5, 6), (7, 6), (6, 5), (6, 7)}
    sym_env = GridNavigationEnv(size=board_size, obstacles=sym_obs)
    s_sym = ((6, 6), sym_env.obstacles, (11, 11), board_size)
    test_states.append(sym_env.state_to_tensor(s_sym))
    
    # Add procedural test states
    for r in range(1, board_size - 1):
        for c in range(1, board_size - 1):
            if (r, c) not in env.obstacles and (r, c) != env.goal:
                s = ((r, c), env.obstacles, env.goal, board_size)
                test_states.append(env.state_to_tensor(s))
                if len(test_states) >= 50:
                    break
        if len(test_states) >= 50:
            break
            
    batch_tensor = torch.cat(test_states, dim=0).to(device)
    print(f"  Evaluating exact symmetry on {batch_tensor.shape[0]} test states x 8 D4 views = {batch_tensor.shape[0]*8} checks...")
    
    # 4. Latency timing benchmark
    warmup_iters = cfg.get("benchmark", {}).get("latency_warmup", 50)
    rep_iters = cfg.get("benchmark", {}).get("latency_repetitions", 200)
    single_input = batch_tensor[:1] # Batch size = 1 (real-time MCTS step)
    
    summary_results = []
    
    for name, model in models.items():
        model.eval()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Symmetry measurement
        metrics = measure_network_equivariance(model, batch_tensor, device=device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = model(single_input)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    
        # Timing (single state decision latency)
        latencies = []
        with torch.no_grad():
            for _ in range(rep_iters):
                t0 = time.perf_counter()
                _ = model(single_input)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1000.0) # ms
                
        latencies = np.array(latencies)
        median_lat = float(np.median(latencies))
        p95_lat = float(np.percentile(latencies, 95))
        mean_lat = float(np.mean(latencies))
        std_lat = float(np.std(latencies))
        
        row = {
            "method": name,
            "trainable_params": params,
            "backbone_inputs_per_state": backbone_samples_map[name],
            "mean_policy_equiv_error": metrics["mean_policy_equiv_error"],
            "max_policy_equiv_error": metrics["max_policy_equiv_error"],
            "mean_value_invar_error": metrics["mean_value_invar_error"],
            "max_value_invar_error": metrics["max_value_invar_error"],
            "median_latency_ms": median_lat,
            "p95_latency_ms": p95_lat,
            "mean_latency_ms": mean_lat,
            "std_latency_ms": std_lat
        }
        summary_results.append(row)
        
        print(f"\n[{name}]")
        print(f"  Params                : {params:,}")
        print(f"  Backbone Inputs/State : {backbone_samples_map[name]}")
        print(f"  Policy Equiv Error    : Mean = {metrics['mean_policy_equiv_error']:.2e}, Max = {metrics['max_policy_equiv_error']:.2e}")
        print(f"  Value Invar Error     : Mean = {metrics['mean_value_invar_error']:.2e}, Max = {metrics['max_value_invar_error']:.2e}")
        print(f"  Decision Latency (ms) : Median = {median_lat:.3f} ms, p95 = {p95_lat:.3f} ms")

    # 5. Save results to results/
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    json_path = os.path.join(results_dir, "exp1_symmetry_compute.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=4)
        
    csv_path = os.path.join(results_dir, "exp1_symmetry_compute.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_results[0].keys()))
        writer.writeheader()
        writer.writerows(summary_results)
        
    print("\n" + "=" * 75)
    print(f"  Saved JSON: {json_path}")
    print(f"  Saved CSV : {csv_path}")
    print("=" * 75)
    return summary_results

if __name__ == "__main__":
    run_experiment_1()
