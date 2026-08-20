import os, sys, json, time, math, random, copy
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autonomous_env import AutonomousNavigationEnv, DynamicAutonomousNavigationEnv
from equivariant_models import D4EquivariantNet, StandardCNN
from mcts_actor_critic import ActorCriticMCTS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 123, 456, 789, 2024]
NUM_EPISODES = 120
MAX_STEPS = 40
LR = 0.002
GAMMA = 0.95
MCTS_SIMS = 15

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def run_astar_dynamic_eval(num_maps=30, size=13):
    """
    Evaluates classic A* re-planning in the dynamic environment.
    At every step, A* recomputes the optimal path based on the current obstacle positions.
    """
    successes = 0
    collisions = 0
    latencies = []
    step_counts = []
    
    for i in range(num_maps):
        env = DynamicAutonomousNavigationEnv(size=size, num_dynamic_obstacles=3)
        state = env.generate_initial_state()
        done = False
        steps = 0
        
        while not done and steps < MAX_STEPS:
            t0 = time.perf_counter()
            # A* calculation on current snapshot
            r_agent, c_agent = env.get_agent_pos(state)
            current_obs = env.get_all_obstacle_positions()
            
            # BFS/A* shortest path
            from collections import deque
            queue = deque([(r_agent, c_agent, [])])
            visited = {(r_agent, c_agent)}
            next_action = None
            
            while queue:
                r, c, path = queue.popleft()
                if (r, c) == env.goal:
                    if len(path) > 0:
                        next_action = path[0]
                    break
                for act_idx, (dr, dc) in enumerate(env.action_vectors):
                    nr, nc = r + dr, c + dc
                    if (0 <= nr < env.size and 0 <= nc < env.size
                            and (nr, nc) not in current_obs
                            and (nr, nc) not in visited):
                        visited.add((nr, nc))
                        queue.append((nr, nc, path + [act_idx]))
                        
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0) # ms
            
            if next_action is None:
                # Trapped: fallback to valid random move
                valid = env.get_valid_actions(state)
                next_action = valid[0] if valid else 0
                
            state, _ = env.step(state, next_action)
            steps += 1
            is_over, winner = env.check_game_over(state)
            if is_over:
                if winner == 1:
                    successes += 1
                elif winner == 2:
                    collisions += 1
                done = True
                step_counts.append(steps)
                
    return {
        "success_rate": float(successes / num_maps * 100.0),
        "collisions_per_run": float(collisions / num_maps),
        "mean_latency_ms": float(np.mean(latencies)),
        "mean_steps": float(np.mean(step_counts) if step_counts else MAX_STEPS)
    }

def train_and_eval_model(model_cls, is_dynamic=True, use_kl_guide=True, is_penalty_rl=False, seed=42):
    set_seed(seed)
    env_class = DynamicAutonomousNavigationEnv if is_dynamic else AutonomousNavigationEnv
    env = env_class(size=13)
    model = model_cls(board_size=13, in_channels=3, num_filters=16, num_layers=4).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    beta = 2.0 if use_kl_guide else 0.0
    beta_min = 0.5
    beta_decay = 0.95
    
    train_collisions = 0
    
    # Training Loop
    for ep in range(1, NUM_EPISODES + 1):
        env.reset_canonical_obstacles()
        if not is_dynamic:
            env.randomize_obstacles(n_obstacles=12)
        else:
            env.init_dynamic_obstacles()
            
        state = env.generate_initial_state()
        traj_states, traj_actions, traj_rewards, traj_probs_h = [], [], [], []
        done = False
        step = 0
        
        while not done and step < MAX_STEPS:
            # Policy forward
            s_tensor = env.state_to_tensor(state).to(DEVICE)
            with torch.no_grad():
                logits, val = model(s_tensor)
                policy = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                
            # Sample action
            valid = env.get_valid_actions(state)
            if not valid:
                break
            
            mask = np.zeros(8, dtype=np.float32)
            mask[valid] = 1.0
            masked_policy = policy * mask
            if np.sum(masked_policy) > 1e-6:
                probs = masked_policy / np.sum(masked_policy)
            else:
                probs = mask / np.sum(mask)
                
            action = np.random.choice(8, p=probs)
            p_h = env.get_heuristic_policy(state)
            
            next_state, _ = env.step(state, action)
            step += 1
            is_over, winner = env.check_game_over(next_state)
            
            if is_over:
                if winner == 1:
                    r = 1.0
                else:
                    r = -5.0 if is_penalty_rl else -1.0
                    train_collisions += 1
                done = True
            else:
                r = -0.05
                
            traj_states.append(state)
            traj_actions.append(action)
            traj_rewards.append(r)
            traj_probs_h.append(p_h)
            state = next_state
            
        # Optimization update
        if traj_states:
            G = 0.0
            returns = []
            for r in reversed(traj_rewards):
                G = r + GAMMA * G
                returns.insert(0, G)
            returns_t = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
            
            s_tensors = torch.cat([env.state_to_tensor(s) for s in traj_states], dim=0).to(DEVICE)
            act_t = torch.tensor(traj_actions, dtype=torch.long, device=DEVICE)
            ph_t = torch.tensor(np.array(traj_probs_h), dtype=torch.float32, device=DEVICE)
            
            logits, vals = model(s_tensors)
            vals = vals.squeeze(-1)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = F.softmax(logits, dim=-1)
            
            advantages = (returns_t - vals.detach())
            pi_act = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)
            loss_pg = -(pi_act * advantages).mean()
            
            loss_val = F.mse_loss(vals, returns_t)
            
            # KL loss
            if use_kl_guide and beta > 0:
                kl_div = F.kl_div(log_probs, ph_t, reduction='batchmean')
            else:
                kl_div = torch.tensor(0.0, device=DEVICE)
                
            ent = -(probs * log_probs).sum(dim=-1).mean()
            loss = loss_pg + 0.5 * loss_val + beta * kl_div - 0.01 * ent
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
        if use_kl_guide:
            beta = max(beta * beta_decay, beta_min)
            
    # Evaluation with MCTS in Dynamic Navigation
    model.eval()
    eval_maps = 25
    eval_succ = 0
    eval_coll = 0
    latencies = []
    
    for _ in range(eval_maps):
        env_eval = env_class(size=13)
        if not is_dynamic:
            env_eval.randomize_obstacles(n_obstacles=12)
        else:
            env_eval.init_dynamic_obstacles()
            
        st = env_eval.generate_initial_state()
        mcts = ActorCriticMCTS(model, c_puct=1.5)
        done = False
        steps = 0
        
        while not done and steps < MAX_STEPS:
            t0 = time.perf_counter()
            actions, probs = mcts.get_action_probabilities(st, 1, env_eval, num_searches=MCTS_SIMS, temp=0.0)
            action = actions[int(np.argmax(probs))] if actions else 0
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0) # ms
            
            st, _ = env_eval.step(st, action)
            steps += 1
            is_over, winner = env_eval.check_game_over(st)
            if is_over:
                if winner == 1:
                    eval_succ += 1
                else:
                    eval_coll += 1
                done = True
                
    return {
        "success_rate": float(eval_succ / eval_maps * 100.0),
        "collisions": int(train_collisions),
        "eval_collisions": int(eval_coll),
        "latency_ms": float(np.mean(latencies))
    }

def main():
    print("=== Starting Dynamic & Safe RL Benchmarks across 5 Seeds ===")
    
    # 1. Classical Re-planning A*
    print("[1/5] Evaluating Classical Re-planning A* in Dynamic Environments...")
    astar_res = run_astar_dynamic_eval(num_maps=30, size=13)
    print(f"  -> A* Dynamic Success: {astar_res['success_rate']:.1f}%, Latency: {astar_res['mean_latency_ms']:.2f} ms")

    results = {
        "astar_dynamic": astar_res,
        "models": {}
    }
    
    configs = [
        ("D4_Equivariant_KL_MCTS (Proposed)", D4EquivariantNet, True, True, False),
        ("Standard_CNN_KL_MCTS", StandardCNN, True, True, False),
        ("Safe_RL_Penalty_CNN", StandardCNN, True, False, True),
        ("Standard_CNN_Unconstrained", StandardCNN, True, False, False),
    ]
    
    for name, m_cls, is_dyn, use_kl, is_pen in configs:
        print(f"\n--- Running {name} across 5 seeds ---")
        succ_list, coll_list, lat_list = [], [], []
        for s in SEEDS:
            res = train_and_eval_model(m_cls, is_dynamic=is_dyn, use_kl_guide=use_kl, is_penalty_rl=is_pen, seed=s)
            succ_list.append(res["success_rate"])
            coll_list.append(res["collisions"])
            lat_list.append(res["latency_ms"])
            print(f"  Seed {s}: Success={res['success_rate']:.1f}%, Collisions={res['collisions']}, Latency={res['latency_ms']:.2f}ms")
            
        results["models"][name] = {
            "success_mean": float(np.mean(succ_list)),
            "success_std": float(np.std(succ_list)),
            "collisions_mean": float(np.mean(coll_list)),
            "collisions_std": float(np.std(coll_list)),
            "latency_mean": float(np.mean(lat_list)),
            "latency_std": float(np.std(lat_list))
        }
        print(f"==> {name} Result: Success={np.mean(succ_list):.1f}+/-{np.std(succ_list):.1f}%, Collisions={np.mean(coll_list):.1f}+/-{np.std(coll_list):.1f}, Latency={np.mean(lat_list):.2f}ms")
        
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dynamic_safe_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"\n[OK] Results successfully saved to {out_path}")

if __name__ == "__main__":
    main()
