import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import time
import random
import torch
import numpy as np

from canonmcts.models.backbones import StandardConvBackbone
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.training.trainer import CanonMCTSTrainer
from canonmcts.evaluation.benchmark import evaluate_model_on_maps
from canonmcts.evaluation.equivariance import measure_network_equivariance

SEEDS = [42, 123, 456, 789, 2024]
NUM_EPOCHS = 15 # 15 epochs * 4 episodes = 60 self-play episodes
EPISODES_PER_EPOCH = 4
BOARD_SIZE = 13
MCTS_SIMS = 15

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_sample_efficiency_experiment():
    print(f"=== Experiment 3: Sample Efficiency & Publication Benchmark ({len(SEEDS)} Seeds) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    models_config = [
        ("CanonMCTS_Heuristic", "canon", 0.5),
        ("CanonMCTS (No Heuristic)", "canon", 0.0),
        ("GFA_MCTS (8-views)", "gfa", 0.0),
        ("Standard_CNN_MCTS", "standard", 0.0),
    ]
    
    results = {
        "metadata": {
            "seeds": SEEDS,
            "board_size": BOARD_SIZE,
            "mcts_sims": MCTS_SIMS,
            "epochs": NUM_EPOCHS,
            "device": str(device)
        },
        "models": {}
    }
    
    env = GridNavigationEnv(size=BOARD_SIZE)
    
    # Test batch for equivariance error
    test_states = [env.state_to_tensor(((r, r+1), env.obstacles, env.goal, BOARD_SIZE)) for r in range(2, 6)]
    test_batch = torch.cat(test_states, dim=0).to(device)
    
    for model_name, m_type, alpha_start in models_config:
        print(f"\n=======================================================")
        print(f" Running Benchmark: {model_name} across {len(SEEDS)} seeds")
        print(f"=======================================================")
        
        seed_records = []
        
        for s in SEEDS:
            set_seed(s)
            
            backbone = StandardConvBackbone(in_channels=3, num_filters=16, num_layers=4, board_size=BOARD_SIZE).to(device)
            if m_type == "canon":
                model = CanonicalD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=BOARD_SIZE, backbone=backbone).to(device)
                backbone_evals = 1
            elif m_type == "gfa":
                model = GFAD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=BOARD_SIZE, backbone=backbone).to(device)
                backbone_evals = 8
            else: # standard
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
                metrics = trainer.train_epoch(num_episodes=EPISODES_PER_EPOCH)
                if epoch % 5 == 0 or epoch == NUM_EPOCHS:
                    print(f"  [Seed {s}] Epoch {epoch}/{NUM_EPOCHS}: Train Succ={metrics['success_rate']*100:.1f}%, Loss={metrics['mean_loss']:.4f}, Alpha={metrics['alpha']:.3f}")
            t_train = time.perf_counter() - t0
            
            # Final Evaluation
            eval_metrics = evaluate_model_on_maps(model, env, num_eval_episodes=20, num_mcts_sims=MCTS_SIMS, device=device)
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
            print(f"  --> Seed {s} Eval: Success={record['success_rate']:.1f}%, SPL={record['spl']:.3f}, Latency={record['latency_mean_ms']:.2f}ms, EquivError={record['policy_equiv_error']:.2e}")
            
        # Aggregate statistics across seeds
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
        
        agg = results["models"][model_name]
        print(f"\n[SUMMARY: {model_name}]")
        print(f"  Success Rate: {agg['success_rate_mean']:.1f} +/- {agg['success_rate_std']:.1f}%")
        print(f"  SPL:          {agg['spl_mean']:.3f} +/- {agg['spl_std']:.3f}")
        print(f"  Latency:      {agg['latency_mean_ms']:.2f} ms (p95: {agg['latency_p95_ms']:.2f} ms)")
        print(f"  Equiv Error:  {agg['policy_equiv_error_mean']:.2e}")
        print(f"  Backbone Evals/Decision: {agg['backbone_evals_per_decision']}")
        
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, "exp3_sample_efficiency_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\n[OK] Benchmark completed! Results saved to {out_file}")

if __name__ == "__main__":
    run_sample_efficiency_experiment()
