import math
import numpy as np
import torch
import torch.nn.functional as F

from ..groups.d4 import (
    NUM_ACTIONS,
    ACTION_PERM,
    canonicalize_state,
    get_stabilizer_action_orbits
)
from ..safety.feasibility import apply_feasibility_shield
from .heuristic_prior import GeometricHeuristicPrior


def aggregate_orbit_priors(priors_canonical, stabilizer):
    """
    Computes orbit prior mass Pbar(c, O) = sum_{a in O} P(a | c).
    Returns:
        orbit_priors: dict mapping orbit_idx -> prior mass float
        orbits: list of action lists
        action_to_orbit: dict mapping action -> orbit_idx
    """
    orbits, action_to_orbit = get_stabilizer_action_orbits(stabilizer)
    orbit_priors = {}
    for o_idx, orb in enumerate(orbits):
        orbit_priors[o_idx] = float(sum(priors_canonical[a] for a in orb))
    return orbit_priors, orbits, action_to_orbit


def lift_orbit_visits_to_canonical_actions(orbit_counts, orbits, temperature=1.0):
    """
    Lifts orbit-level visit counts Nbar(c, O) to canonical action distribution:
        pihat_c(a) = pibar_N(O_c(a) | c) / |O_c(a)|
    """
    num_orbits = len(orbits)
    if temperature <= 1e-4:
        best_o = int(np.argmax(orbit_counts))
        pi_c = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for a in orbits[best_o]:
            pi_c[a] = 1.0 / len(orbits[best_o])
        return pi_c

    orbit_counts_temp = np.array(orbit_counts, dtype=np.float32) ** (1.0 / max(temperature, 1e-4))
    sum_temp = np.sum(orbit_counts_temp)
    if sum_temp > 1e-8:
        pibar = orbit_counts_temp / sum_temp
    else:
        pibar = np.ones(num_orbits, dtype=np.float32) / num_orbits

    pi_c = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for o_idx, orb in enumerate(orbits):
        prob_per_action = pibar[o_idx] / len(orb)
        for a in orb:
            pi_c[a] = prob_per_action
    return pi_c


def lift_canonical_distribution_to_state(pi_c, kappa):
    """
    Lifts canonical action distribution pihat_c to original state orientation:
        pihat_s(a) = pihat_c(rho_A(kappa) * a)
    """
    pi_s = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for a in range(NUM_ACTIONS):
        act_c = ACTION_PERM[kappa, a]
        pi_s[a] = pi_c[act_c]
    return pi_s


class MCTSNode:
    """
    Node in the Orbit-Canonical MCTS Search Tree.
    """
    def __init__(self, state, parent=None, prior_p=0.0):
        self.state = state
        self.parent = parent
        self.prior_p = prior_p
        self.children = {} # map: action -> MCTSNode
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False

    @property
    def q_value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def expand(self, safe_actions, priors):
        """
        Expands children for safe actions only.
        """
        for a in safe_actions:
            self.children[a] = MCTSNode(state=None, parent=self, prior_p=float(priors[a]))
        self.is_expanded = True


class OrbitCanonicalMCTS:
    """
    Orbit-Canonical MCTS (OC-MCTS) with Stabilizer-Aware Neural Evaluator,
    Orbit-Level PUCT Planning, Feasibility Shield, and Curriculum Geometric Prior.
    """
    def __init__(self, model, c_puct=1.5, num_simulations=15, alpha_heuristic=0.0, device="cpu"):
        self.model = model
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.alpha_heuristic = alpha_heuristic
        self.device = device
        self.heuristic_calculator = GeometricHeuristicPrior(temperature=1.0)
        self.last_expanded_nodes = 0
        self.last_neural_evals = 0

    def search(self, root_state, env, temperature=1.0):
        """
        Executes finite-budget PUCT search starting from root_state.
        Returns:
            visit_distribution: np.ndarray of shape (8,) summing to 1.0.
        """
        root = MCTSNode(state=root_state)
        self.last_expanded_nodes = 1
        self.last_neural_evals = 1
        
        # Initial expansion of root
        safe_actions = env.get_safe_actions(root_state)
        priors, _ = self.evaluate_state(root_state, env)
        root.expand(safe_actions, priors)

        for _ in range(self.num_simulations):
            node = root
            state = root_state
            search_path = [node]
            actions_taken = []
            
            # 1. Selection
            while node.is_expanded and node.children:
                best_score = -float('inf')
                best_act = None
                best_child = None
                
                sum_n = sum(c.visit_count for c in node.children.values())
                sqrt_sum_n = math.sqrt(sum_n)
                
                for a, child in node.children.items():
                    u = self.c_puct * child.prior_p * sqrt_sum_n / (1.0 + child.visit_count)
                    score = child.q_value + u
                    if score > best_score:
                        best_score = score
                        best_act = a
                        best_child = child
                        
                actions_taken.append(best_act)
                # Deterministic transition
                next_state, reward, done, info = env.step(state, best_act)
                best_child.state = next_state
                node = best_child
                search_path.append(node)
                state = next_state
                
                if done:
                    break
                    
            # 2. Evaluation & Expansion
            leaf_node = node
            if done:
                # Terminal leaf
                leaf_value = reward
            else:
                priors, leaf_value = self.evaluate_state(state, env)
                safe_acts = env.get_safe_actions(state)
                leaf_node.expand(safe_acts, priors)
                self.last_expanded_nodes += 1
                self.last_neural_evals += 1
                
            # 3. Backpropagation (running mean value)
            v = leaf_value
            for nd in reversed(search_path):
                nd.visit_count += 1
                nd.value_sum += v

        # Extract visit counts for root actions
        counts = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for a, child in root.children.items():
            counts[a] = child.visit_count
            
        if temperature <= 1e-4:
            best_a = int(np.argmax(counts))
            target = np.zeros(NUM_ACTIONS, dtype=np.float32)
            target[best_a] = 1.0
            return target
        else:
            counts_temp = counts ** (1.0 / max(temperature, 1e-4))
            s = np.sum(counts_temp)
            if s > 1e-8:
                return counts_temp / s
            else:
                target = np.zeros(NUM_ACTIONS, dtype=np.float32)
                for a in safe_actions:
                    target[a] = 1.0 / len(safe_actions)
                return target

    def evaluate_state(self, state, env):
        """
        Evaluates state using the model, applies feasibility shield and heuristic mixing.
        """
        self.model.eval()
        s_tensor = env.state_to_tensor(state).to(self.device)
        with torch.no_grad():
            logits, val = self.model(s_tensor)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            v = float(val.item())
            
        safe_actions = env.get_safe_actions(state)
        # Apply feasibility shield
        shielded_probs = apply_feasibility_shield(probs, safe_actions)
        # Apply heuristic curriculum mixing
        mixed_probs = self.heuristic_calculator.get_mixed_prior(
            shielded_probs, state, env, alpha=self.alpha_heuristic
        )
        return mixed_probs, v

