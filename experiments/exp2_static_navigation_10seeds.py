import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import csv
import time
import yaml
import numpy as np
import torch

from experiments.run_pilot_static import train_single_seed, load_protocol

def run_10seed_benchmark():
    print("=" * 75)
    print("  EXPERIMENT 2: 10-Seed Publication Benchmark on 13x13 Static Navigation")
    print("=" * 75)
    
    cfg = load_protocol()
    publication_seeds = cfg.get("experiment", {}).get("publication_seeds", list(range(10)))
    methods = ["cnn_mcts", "gfa_mcts", "oc_mcts", "oc_mcts_h"]
    
    all_results = []
    for method in methods:
        print(f"\n>>> Running Method: {method.upper()} across 10 seeds {publication_seeds} <<<")
        for seed in publication_seeds:
            res = train_single_seed(method, seed, cfg)
            all_results.append(res)
            
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    json_path = os.path.join(results_dir, "exp2_10seed_static_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)
        
    csv_path = os.path.join(results_dir, "exp2_10seed_static_results.csv")
    csv_rows = [{k: v for k, v in r.items() if not k.startswith("curve_")} for r in all_results]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
        
    print(f"\nSaved 10-seed JSON: {json_path}")
    print(f"Saved 10-seed CSV : {csv_path}")

if __name__ == "__main__":
    run_10seed_benchmark()
