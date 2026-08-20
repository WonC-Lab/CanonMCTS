import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import time
import torch
import numpy as np

from canonmcts.models.backbones import StandardConvBackbone
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net

def run_experiment_2():
    print("=== Experiment 2: GFA vs. CanonNet Computational Cost & Latency Benchmark ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    backbone = StandardConvBackbone(in_channels=3, num_filters=16, num_layers=4, board_size=13).to(device)
    model_gfa = GFAD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13, backbone=backbone).to(device)
    model_canon = CanonicalD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13, backbone=backbone).to(device)
    
    batch_sizes = [1, 8, 32, 128]
    num_warmup = 10
    num_trials = 100
    
    results = {}
    
    for B in batch_sizes:
        print(f"\n--- Benchmarking Batch Size B = {B} ({num_trials} trials) ---")
        x = torch.randn(B, 3, 13, 13, device=device)
        
        # Warmup
        for _ in range(num_warmup):
            _ = model_gfa(x)
            _ = model_canon(x)
            
        if device.type == "cuda":
            torch.cuda.synchronize()
            
        # Benchmark GFA
        gfa_latencies = []
        for _ in range(num_trials):
            t0 = time.perf_counter()
            _ = model_gfa(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            gfa_latencies.append((t1 - t0) * 1000.0) # ms
            
        # Benchmark CanonNet
        canon_latencies = []
        for _ in range(num_trials):
            t0 = time.perf_counter()
            _ = model_canon(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            canon_latencies.append((t1 - t0) * 1000.0) # ms
            
        results[f"B_{B}"] = {
            "gfa_evaluations_per_state": 8,
            "canon_evaluations_per_state": 1,
            "gfa_latency_mean_ms": float(np.mean(gfa_latencies)),
            "gfa_latency_median_ms": float(np.median(gfa_latencies)),
            "gfa_latency_p95_ms": float(np.percentile(gfa_latencies, 95)),
            "canon_latency_mean_ms": float(np.mean(canon_latencies)),
            "canon_latency_median_ms": float(np.median(canon_latencies)),
            "canon_latency_p95_ms": float(np.percentile(canon_latencies, 95)),
            "speedup_ratio": float(np.mean(gfa_latencies) / max(np.mean(canon_latencies), 1e-4))
        }
        
        print(f"  GFA (8-views):       Mean = {np.mean(gfa_latencies):.2f} ms, Median = {np.median(gfa_latencies):.2f} ms, p95 = {np.percentile(gfa_latencies, 95):.2f} ms")
        print(f"  CanonNet (1-view):   Mean = {np.mean(canon_latencies):.2f} ms, Median = {np.median(canon_latencies):.2f} ms, p95 = {np.percentile(canon_latencies, 95):.2f} ms")
        print(f"  >> CanonNet Forward Speedup: {results[f'B_{B}']['speedup_ratio']:.2f}x")
        
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, "exp2_cost_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\n[OK] Results saved to {out_file}")

if __name__ == "__main__":
    run_experiment_2()
