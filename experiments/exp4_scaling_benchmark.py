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
from canonmcts.training.trainer import CanonMCTSTrainer
from canonmcts.evaluation.benchmark import evaluate_model_on_maps

SEEDS = [42, 123, 456]
SCALING_SIZES = [21, 51]
MCTS_SIMS = 15
NUM_EPOCHS = 15

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_scaling_benchmark():
    print("=========================================================================")
    print("  Phase 3D: Grid Scaling Benchmark (21x21 and 51x51 Search Horizons)")
    print("=========================================================================")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    scaling_results = {}
    
    for size in SCALING_SIZES:
        print(f"\n#####################################################################")
        print(f"  Evaluating Grid Size: {size}x{size}")
        print(f"#####################################################################")
        
        env = GridNavigationEnv(size=size)
        scaling_results[f"grid_{size}x{size}"] = {}
        
        models_to_test = [
            ("CanonMCTS_H", "canon", 0.5),
            ("GFA_MCTS", "gfa", 0.0),
            ("CNN_MCTS", "standard", 0.0)
        ]
        
        for model_name, m_type, alpha_start in models_to_test:
            print(f"\n--- Testing {model_name} on {size}x{size} Grid across {len(SEEDS)} seeds ---")
            seed_records = []
            
            for s in SEEDS:
                set_seed(s)
                backbone = ResidualSpatialBackbone(in_channels=3, num_filters=24, num_blocks=3, board_size=size).to(device)
                if m_type == "canon":
                    model = CanonicalD4Net(in_channels=3, num_filters=24, board_size=size, backbone=backbone).to(device)
                    backbone_evals = 1
                elif m_type == "gfa":
                    model = GFAD4Net(in_channels=3, num_filters=24, board_size=size, backbone=backbone).to(device)
                    backbone_evals = 8
                else:
                    model = backbone
                    backbone_evals = 1
                    
                trainer = CanonMCTSTrainer(
                    model=model,
                    env=env,
                    lr=0.002,
                    num_mcts_sims=MCTS_SIMS,
                    alpha_start=alpha_start,
                    alpha_decay=0.95,
                    device=device
                )
                
                t0 = time.perf_counter()
                for epoch in range(1, NUM_EPOCHS + 1):
                    _ = trainer.train_epoch(num_episodes=4)
                train_time = time.perf_counter() - t0
                
                eval_metrics = evaluate_model_on_maps(model, env, num_eval_episodes=15, num_mcts_sims=MCTS_SIMS, max_steps=size*3, device=device)
                record = {
                    "seed": s,
                    "train_time_sec": float(train_time),
                    "success_rate": eval_metrics["success_rate"],
                    "spl": eval_metrics["spl"],
                    "mean_steps": eval_metrics["mean_steps"],
                    "latency_median_ms": eval_metrics["latency_median_ms"],
                    "backbone_evals_per_decision": backbone_evals
                }
                seed_records.append(record)
                print(f"  [Seed {s}] Succ: {record['success_rate']:.1f}%, SPL: {record['spl']:.3f}, Latency: {record['latency_median_ms']:.2f}ms")
                
            scaling_results[f"grid_{size}x{size}"][model_name] = {
                "success_rate_mean": float(np.mean([r["success_rate"] for r in seed_records])),
                "success_rate_std": float(np.std([r["success_rate"] for r in seed_records])),
                "spl_mean": float(np.mean([r["spl"] for r in seed_records])),
                "spl_std": float(np.std([r["spl"] for r in seed_records])),
                "latency_median_ms": float(np.median([r["latency_median_ms"] for r in seed_records])),
                "backbone_evals_per_decision": backbone_evals
            }
            
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, "exp4_scaling_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(scaling_results, f, indent=4)
    print(f"\n[OK] Scaling benchmark saved to {out_file}")

if __name__ == "__main__":
    run_scaling_benchmark()
