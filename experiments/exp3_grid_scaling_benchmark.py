import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import csv
import time
import yaml
import numpy as np
import torch

from canonmcts.models.backbones import ResidualSpatialBackbone
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.evaluation.benchmark import evaluate_model_on_maps

def run_grid_scaling():
    print("=" * 75)
    print("  EXPERIMENT 3: Grid Dimension Scaling Benchmark (21x21 and 51x51)")
    print("=" * 75)
    
    device = torch.device("cpu")
    sizes = [21, 51]
    methods = ["cnn_mcts", "gfa_mcts", "oc_mcts"]
    
    results = []
    for size in sizes:
        print(f"\n--- Benchmarking Grid Size: {size}x{size} ---")
        env = GridNavigationEnv(size=size)
        
        for method in methods:
            backbone = ResidualSpatialBackbone(in_channels=3, num_filters=24, num_blocks=3, board_size=size).to(device)
            if method == "cnn_mcts":
                model = backbone
                backbone_samples = 1
            elif method == "gfa_mcts":
                model = GFAD4Net(in_channels=3, backbone=backbone).to(device)
                backbone_samples = 8
            elif method == "oc_mcts":
                model = CanonicalD4Net(in_channels=3, backbone=backbone).to(device)
                backbone_samples = 1
            else:
                continue
                
            eval_metrics = evaluate_model_on_maps(
                model=model,
                env=env,
                num_eval_episodes=15,
                num_mcts_sims=15,
                max_steps=size * 3,
                device=device
            )
            
            res = {
                "grid_size": size,
                "method": method,
                "backbone_samples_per_state": backbone_samples,
                "success_rate": eval_metrics["success_rate"],
                "spl": eval_metrics["spl"],
                "mean_steps": eval_metrics["mean_steps"],
                "median_latency_ms": eval_metrics.get("latency_median_ms", eval_metrics.get("median_latency_ms", 0.0)),
                "p95_latency_ms": eval_metrics.get("latency_p95_ms", eval_metrics.get("p95_latency_ms", 0.0))
            }
            results.append(res)
            print(f"  [{method:10s} | {size}x{size}] Success: {res['success_rate']:5.1f}% | SPL: {res['spl']:.3f} | Latency: {res['median_latency_ms']:.2f}ms")
            
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    json_path = os.path.join(results_dir, "exp3_scaling_benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    print(f"\nSaved scaling benchmark JSON: {json_path}")

if __name__ == "__main__":
    run_grid_scaling()
