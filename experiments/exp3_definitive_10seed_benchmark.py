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
from canonmcts.evaluation.equivariance import measure_network_equivariance

# 10 Frozen Publication Seeds (Phase 3A)
SEEDS = [42, 123, 456, 789, 1001, 1337, 2024, 3141, 5555, 9999]
NUM_EPOCHS = 20 # 20 epochs * 4 self-play episodes = 80 episodes per run
EPISODES_PER_EPOCH = 4
BOARD_SIZE = 13
MCTS_SIMS = 15

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_definitive_10seed_benchmark():
    print(f"=========================================================================")
    print(f"  Phase 3A/3C: Definitive 10-Seed Publication Benchmark ({BOARD_SIZE}x{BOARD_SIZE} Grid)")
    print(f"=========================================================================")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device}")
    
    models_config = [
        ("CanonMCTS_H", "canon", 0.5),
        ("CanonMCTS", "canon", 0.0),
        ("GFA_MCTS", "gfa", 0.0),
        ("CNN_MCTS", "standard", 0.0),
    ]
    
    results = {
        "protocol": {
            "seeds": SEEDS,
            "board_size": BOARD_SIZE,
            "mcts_sims": MCTS_SIMS,
            "epochs": NUM_EPOCHS,
            "episodes_per_epoch": EPISODES_PER_EPOCH,
            "total_train_episodes": NUM_EPOCHS * EPISODES_PER_EPOCH,
            "device": str(device)
        },
        "models": {}
    }
    
    env = GridNavigationEnv(size=BOARD_SIZE)
    test_states = [env.state_to_tensor(((r, r+1), env.obstacles, env.goal, BOARD_SIZE)) for r in range(2, 6)]
    test_batch = torch.cat(test_states, dim=0).to(device)
    
    for model_name, m_type, alpha_start in models_config:
        print(f"\n---------------------------------------------------------")
        print(f" Starting 10-Seed Evaluation: {model_name}")
        print(f"---------------------------------------------------------")
        
        seed_records = []
        
        for s in SEEDS:
            set_seed(s)
            
            backbone = ResidualSpatialBackbone(in_channels=3, num_filters=24, num_blocks=3, board_size=BOARD_SIZE).to(device)
            if m_type == "canon":
                model = CanonicalD4Net(in_channels=3, num_filters=24, board_size=BOARD_SIZE, backbone=backbone).to(device)
                backbone_evals = 1
            elif m_type == "gfa":
                model = GFAD4Net(in_channels=3, num_filters=24, board_size=BOARD_SIZE, backbone=backbone).to(device)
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
                alpha_min=0.05 if alpha_start > 0 else 0.0,
                device=device
            )
            
            t0 = time.perf_counter()
            for epoch in range(1, NUM_EPOCHS + 1):
                metrics = trainer.train_epoch(num_episodes=EPISODES_PER_EPOCH)
            t_train = time.perf_counter() - t0
            
            # Unseen map evaluation
            eval_alpha = 0.2 if alpha_start > 0 else 0.0
            eval_metrics = evaluate_model_on_maps(model, env, num_eval_episodes=20, num_mcts_sims=MCTS_SIMS, alpha_heuristic=eval_alpha, device=device)
            equiv_metrics = measure_network_equivariance(model, test_batch, device=device)
            
            record = {
                "seed": s,
                "train_time_sec": float(t_train),
                "success_rate": eval_metrics["success_rate"],
                "spl": eval_metrics["spl"],
                "mean_steps": eval_metrics["mean_steps"],
                "collisions_rate": eval_metrics["collisions_rate"],
                "latency_mean_ms": eval_metrics["latency_mean_ms"],
                "latency_median_ms": eval_metrics["latency_median_ms"],
                "latency_p95_ms": eval_metrics["latency_p95_ms"],
                "policy_equiv_error": equiv_metrics["mean_policy_equiv_error"],
                "backbone_evals_per_decision": backbone_evals
            }
            seed_records.append(record)
            print(f"  [Seed {s:>4}] Succ: {record['success_rate']:>5.1f}% | SPL: {record['spl']:>5.3f} | Latency: {record['latency_mean_ms']:>6.2f}ms | EquivErr: {record['policy_equiv_error']:.2e}")
            
        results["models"][model_name] = {
            "per_seed": seed_records,
            "success_rate_mean": float(np.mean([r["success_rate"] for r in seed_records])),
            "success_rate_std": float(np.std([r["success_rate"] for r in seed_records])),
            "spl_mean": float(np.mean([r["spl"] for r in seed_records])),
            "spl_std": float(np.std([r["spl"] for r in seed_records])),
            "latency_mean_ms": float(np.mean([r["latency_mean_ms"] for r in seed_records])),
            "latency_median_ms": float(np.median([r["latency_median_ms"] for r in seed_records])),
            "latency_p95_ms": float(np.mean([r["latency_p95_ms"] for r in seed_records])),
            "policy_equiv_error_mean": float(np.mean([r["policy_equiv_error"] for r in seed_records])),
            "backbone_evals_per_decision": backbone_evals
        }
        
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, "exp3_10seed_definitive_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    # Generate publication LaTeX table snippet
    print(f"\n=========================================================================")
    print(f"  MAIN PUBLICATION TABLE (10 Seeds Mean +/- Std)")
    print(f"=========================================================================")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{10-Seed Definitive Benchmark on $13\times 13$ Autonomous Navigation Grid.}")
    print(r"\label{tab:main_results}")
    print(r"\begin{tabular}{lccccc}")
    print(r"\toprule")
    print(r"Method & Backbone Evals/Dec. & Equiv. Error ($E_\pi$) & Success Rate (\%) & SPL & Median Latency (ms) \\")
    print(r"\midrule")
    for m_name, data in results["models"].items():
        print(f"{m_name:<18} & {data['backbone_evals_per_decision']:<5} & ${data['policy_equiv_error_mean']:.1e}$ & ${data['success_rate_mean']:.1f} \\pm {data['success_rate_std']:.1f}$ & ${data['spl_mean']:.3f} \\pm {data['spl_std']:.3f}$ & ${data['latency_median_ms']:.2f}$ \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print(f"\n[OK] Results and LaTeX Table saved to {out_file}")

if __name__ == "__main__":
    run_definitive_10seed_benchmark()
