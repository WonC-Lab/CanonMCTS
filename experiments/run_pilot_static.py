import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import csv
import time
import yaml
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F

from canonmcts.models.backbones import ResidualSpatialBackbone
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.planning.orbit_mcts import OrbitCanonicalMCTS
from canonmcts.safety.feasibility import get_safe_actions
from canonmcts.training.losses import AlphaZeroDistillationLoss
from canonmcts.evaluation.benchmark import compute_shortest_path_length

def load_protocol():
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "protocol_v1.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

def evaluate_agent(model, env, num_eval_episodes=20, num_sims=15, alpha_heuristic=0.0, max_steps=40, device="cpu", use_mcts=True):
    """Evaluates agent on fixed evaluation maps."""
    model.eval()
    if use_mcts:
        mcts = OrbitCanonicalMCTS(
            model=model,
            c_puct=1.5,
            num_simulations=num_sims,
            alpha_heuristic=alpha_heuristic,
            device=device
        )
    
    successes = 0
    collisions = 0
    spl_scores = []
    path_lengths = []
    latencies = []
    
    for ep in range(num_eval_episodes):
        state = env.get_initial_state()
        agent_pos, obstacles, goal_pos, size = state
        opt_len = compute_shortest_path_length(env, agent_pos, goal_pos, obstacles)
        
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            t0 = time.perf_counter()
            if use_mcts:
                policy = mcts.search(state, env, temperature=0.0)
                action = int(np.argmax(policy))
            else:
                s_t = env.state_to_tensor(state).to(device)
                with torch.no_grad():
                    logits, _ = model(s_t)
                    safe_actions = get_safe_actions(state, env)
                    mask = torch.zeros_like(logits)
                    mask[0, safe_actions] = 1.0
                    masked_logits = logits + torch.log(mask + 1e-8)
                    action = int(torch.argmax(masked_logits, dim=-1).item())
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
            
            next_state, reward, done, info = env.step(state, action)
            state = next_state
            steps += 1
            
            if done:
                if info.get("success", False):
                    successes += 1
                    spl_scores.append(opt_len / max(steps, opt_len))
                else:
                    spl_scores.append(0.0)
                if info.get("collision", False):
                    collisions += 1
                path_lengths.append(steps)
                
    return {
        "success_rate": float(successes / num_eval_episodes * 100.0),
        "spl": float(np.mean(spl_scores)) if spl_scores else 0.0,
        "mean_steps": float(np.mean(path_lengths)) if path_lengths else 0.0,
        "collision_rate": float(collisions / num_eval_episodes * 100.0),
        "median_latency_ms": float(np.median(latencies)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
    }

def train_single_seed(method_name, seed, cfg):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(cfg.get("experiment", {}).get("device", "cpu"))
    
    board_size = cfg.get("environment", {}).get("default_size", 13)
    num_filters = cfg.get("network", {}).get("num_filters", 24)
    num_blocks = cfg.get("network", {}).get("num_blocks", 3)
    
    num_episodes = 80 # Pilot budget per seed
    eval_interval = 20
    batch_size = cfg.get("training", {}).get("batch_size", 32)
    lr = cfg.get("training", {}).get("learning_rate", 0.001)
    num_sims = cfg.get("planning", {}).get("num_simulations", 15)
    
    # Instantiate architecture
    backbone = ResidualSpatialBackbone(in_channels=3, num_filters=num_filters, num_blocks=num_blocks, board_size=board_size).to(device)
    
    use_mcts = True
    use_curriculum = False
    backbone_samples_per_eval = 1
    
    if method_name == "cnn":
        model = backbone
        use_mcts = False
        use_curriculum = False
        backbone_samples_per_eval = 1
    elif method_name == "cnn_mcts":
        model = backbone
        use_mcts = True
        use_curriculum = False
        backbone_samples_per_eval = 1
    elif method_name == "cnn_mcts_h":
        model = backbone
        use_mcts = True
        use_curriculum = True
        backbone_samples_per_eval = 1
    elif method_name == "gfa_mcts":
        model = GFAD4Net(in_channels=3, backbone=backbone).to(device)
        use_mcts = True
        use_curriculum = False
        backbone_samples_per_eval = 8
    elif method_name == "gfa_mcts_h":
        model = GFAD4Net(in_channels=3, backbone=backbone).to(device)
        use_mcts = True
        use_curriculum = True
        backbone_samples_per_eval = 8
    elif method_name == "oc_mcts":
        model = CanonicalD4Net(in_channels=3, backbone=backbone).to(device)
        use_mcts = True
        use_curriculum = False
        backbone_samples_per_eval = 1
    elif method_name == "oc_mcts_h":
        model = CanonicalD4Net(in_channels=3, backbone=backbone).to(device)
        use_mcts = True
        use_curriculum = True
        backbone_samples_per_eval = 1
    else:
        raise ValueError(f"Unknown method: {method_name}")
        
    env = GridNavigationEnv(size=board_size)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = AlphaZeroDistillationLoss(lambda_v=0.5, lambda_ent=0.01)
    
    mcts_planner = OrbitCanonicalMCTS(
        model=model,
        c_puct=1.5,
        num_simulations=num_sims,
        device=device
    ) if use_mcts else None
    
    replay_buffer = []
    total_env_steps = 0
    total_collisions = 0
    total_backbone_evals = 0
    
    alpha = 1.0 if use_curriculum else 0.0
    alpha_decay = 0.96
    
    curve_steps = []
    curve_success = []
    curve_spl = []
    
    start_time = time.perf_counter()
    
    for ep in range(1, num_episodes + 1):
        state = env.get_initial_state()
        done = False
        ep_states, ep_targets, ep_rewards = [], [], []
        
        while not done and len(ep_states) < 40:
            if use_mcts:
                mcts_planner.alpha_heuristic = alpha
                pi_target = mcts_planner.search(state, env, temperature=1.0)
                action = int(np.random.choice(8, p=pi_target))
                total_backbone_evals += num_sims * backbone_samples_per_eval
            else:
                s_t = env.state_to_tensor(state).to(device)
                with torch.no_grad():
                    logits, _ = model(s_t)
                    safe_actions = get_safe_actions(state, env)
                    mask = torch.zeros_like(logits)
                    mask[0, safe_actions] = 1.0
                    masked_logits = logits + torch.log(mask + 1e-8)
                    probs = F.softmax(masked_logits, dim=-1).cpu().numpy()[0]
                    action = int(np.random.choice(8, p=probs))
                    pi_target = probs
                total_backbone_evals += 1
                
            next_state, reward, done, info = env.step(state, action)
            total_env_steps += 1
            if info.get("collision", False):
                total_collisions += 1
                
            ep_states.append(state)
            ep_targets.append(pi_target)
            ep_rewards.append(reward)
            state = next_state
            
        # Compute discounted returns
        gamma = 0.95
        G = 0.0
        returns = []
        for r in reversed(ep_rewards):
            G = r + gamma * G
            returns.insert(0, G)
            
        for s, pi, ret in zip(ep_states, ep_targets, returns):
            s_t = env.state_to_tensor(s)
            replay_buffer.append((s_t, pi, ret))
            
        if len(replay_buffer) > 3000:
            replay_buffer = replay_buffer[-3000:]
            
        # Train batch
        if len(replay_buffer) >= batch_size:
            model.train()
            idx = np.random.choice(len(replay_buffer), size=batch_size, replace=False)
            b_s = torch.cat([replay_buffer[i][0] for i in idx], dim=0).to(device)
            b_pi = torch.tensor(np.array([replay_buffer[i][1] for i in idx]), dtype=torch.float32, device=device)
            b_ret = torch.tensor(np.array([replay_buffer[i][2] for i in idx]), dtype=torch.float32, device=device)
            
            logits, vals = model(b_s)
            loss_dict = loss_fn(logits, vals, b_pi, b_ret)
            
            optimizer.zero_grad()
            loss_dict["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
        if use_curriculum:
            alpha = max(alpha * alpha_decay, 0.0)
            
        # Periodic evaluation
        if ep % eval_interval == 0 or ep == num_episodes:
            eval_metrics = evaluate_agent(
                model=model,
                env=env,
                num_eval_episodes=20,
                num_sims=num_sims,
                alpha_heuristic=0.0,
                device=device,
                use_mcts=use_mcts
            )
            curve_steps.append(total_env_steps)
            curve_success.append(eval_metrics["success_rate"])
            curve_spl.append(eval_metrics["spl"])
            print(f"  [{method_name} | Seed {seed}] Ep {ep:3d}/{num_episodes} | Steps: {total_env_steps:5d} | Success: {eval_metrics['success_rate']:5.1f}% | SPL: {eval_metrics['spl']:.3f} | Latency: {eval_metrics['median_latency_ms']:.2f}ms")
            
    wall_clock = time.perf_counter() - start_time
    final_eval = evaluate_agent(model, env, num_eval_episodes=30, num_sims=num_sims, alpha_heuristic=0.0, device=device, use_mcts=use_mcts)
    
    # Calculate AUC
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc_score = float(trapz_fn(curve_success, curve_steps) / max(curve_steps[-1], 1)) if len(curve_steps) > 1 else float(curve_success[-1] if curve_success else 0.0)

    # Calculate Steps-to-80%
    steps_to_80 = None
    for s_step, s_succ in zip(curve_steps, curve_success):
        if s_succ >= 80.0:
            steps_to_80 = s_step
            break
    if steps_to_80 is None:
        steps_to_80 = 3201 # Sentinel for > 3200

    neural_evals_per_dec = (1 + num_sims) if use_mcts else 1
    backbone_inputs_per_state = backbone_samples_per_eval
    backbone_inputs_per_dec = neural_evals_per_dec * backbone_inputs_per_state
    
    return {
        "method": method_name,
        "seed": seed,
        "total_env_steps": total_env_steps,
        "final_success_rate": final_eval["success_rate"],
        "final_spl": final_eval["spl"],
        "steps_to_80": steps_to_80,
        "auc_success": auc_score,
        "collisions_per_1k_steps": float(total_collisions / max(total_env_steps, 1) * 1000.0),
        "neural_evals_per_decision": neural_evals_per_dec,
        "backbone_inputs_per_state": backbone_inputs_per_state,
        "backbone_inputs_per_decision": backbone_inputs_per_dec,
        "total_backbone_evals": total_backbone_evals,
        "median_latency_ms": final_eval["median_latency_ms"],
        "p95_latency_ms": final_eval["p95_latency_ms"],
        "wall_clock_sec": float(wall_clock),
        "curve_steps": curve_steps,
        "curve_success": curve_success,
        "curve_spl": curve_spl
    }

def run_pilot():
    print("=" * 75)
    print("  PHASE 7: 3-Seed Pilot Benchmark on 13x13 Navigation (Seeds: 0, 1, 2)")
    print("=" * 75)
    
    cfg = load_protocol()
    pilot_seeds = cfg.get("experiment", {}).get("pilot_seeds", [0, 1, 2])
    methods = ["cnn_mcts", "gfa_mcts", "oc_mcts", "oc_mcts_h"]
    
    all_results = []
    
    for method in methods:
        print(f"\n>>> Running Method: {method.upper()} across seeds {pilot_seeds} <<<")
        for seed in pilot_seeds:
            res = train_single_seed(method, seed, cfg)
            all_results.append(res)
            
    # Save pilot results
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    json_path = os.path.join(results_dir, "pilot_3seed_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)
        
    # Summary aggregation table
    csv_path = os.path.join(results_dir, "pilot_3seed_results.csv")
    csv_rows = []
    for r in all_results:
        row = {k: v for k, v in r.items() if not k.startswith("curve_")}
        csv_rows.append(row)
        
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
        
    print("\n" + "=" * 75)
    print("  PILOT 3-SEED AGGREGATE SUMMARY")
    print("=" * 75)
    for method in methods:
        m_res = [r for r in all_results if r["method"] == method]
        succ = [r["final_success_rate"] for r in m_res]
        spl = [r["final_spl"] for r in m_res]
        auc = [r["auc_success"] for r in m_res]
        coll = [r["collisions_per_1k_steps"] for r in m_res]
        lat = [r["median_latency_ms"] for r in m_res]
        evals = [r["total_backbone_evals"] for r in m_res]
        wall = [r["wall_clock_sec"] for r in m_res]
        print(f"[{method:10s}] Success: {np.mean(succ):5.1f}±{np.std(succ):4.1f}% | SPL: {np.mean(spl):.3f}±{np.std(spl):.3f} | AUC: {np.mean(auc):5.1f} | Coll/1k: {np.mean(coll):.1f} | Latency: {np.mean(lat):.2f}ms | Backbone Evals: {int(np.mean(evals)):,d} | Wall-clock: {np.mean(wall):.1f}s")
        
    print(f"\nSaved raw JSON: {json_path}")
    print(f"Saved raw CSV : {csv_path}")

if __name__ == "__main__":
    run_pilot()
