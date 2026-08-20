import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import unittest
import numpy as np
import torch

from canonmcts.groups.d4 import (
    NUM_GROUP_ELEMENTS,
    NUM_ACTIONS,
    D4_MUL,
    D4_INV,
    ACTION_PERM,
    canonicalize_state,
    transform_tensor_torch
)
from canonmcts.models.canonical_d4 import CanonicalD4Net
from canonmcts.models.gfa_d4 import GFAD4Net
from canonmcts.models.backbones import StandardConvBackbone
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.planning.orbit_mcts import OrbitCanonicalMCTS
from canonmcts.safety.feasibility import apply_feasibility_shield
from canonmcts.evaluation.equivariance import measure_network_equivariance

class TestCanonMCTS(unittest.TestCase):

    def test_d4_group_axioms(self):
        """Test 1: Group axioms (Identity, Inverse, Closure)."""
        for g in range(NUM_GROUP_ELEMENTS):
            g_inv = D4_INV[g]
            self.assertEqual(D4_MUL[g, g_inv], 0, f"g * g^-1 must be identity for g={g}")
            self.assertEqual(D4_MUL[g_inv, g], 0, f"g^-1 * g must be identity for g={g}")
            self.assertEqual(D4_MUL[0, g], g, f"e * g must be g for g={g}")
            self.assertEqual(D4_MUL[g, 0], g, f"g * e must be g for g={g}")

    def test_action_representation_homomorphism(self):
        """Test 2: Action permutation representation homomorphism rho(g1 * g2) = rho(g1) * rho(g2)."""
        for g1 in range(NUM_GROUP_ELEMENTS):
            for g2 in range(NUM_GROUP_ELEMENTS):
                g_comp = D4_MUL[g1, g2]
                for a in range(NUM_ACTIONS):
                    act_comp = ACTION_PERM[g_comp, a]
                    act_seq = ACTION_PERM[g1, ACTION_PERM[g2, a]]
                    self.assertEqual(act_comp, act_seq, f"Homomorphism failed for g1={g1}, g2={g2}, a={a}")

    def test_env_transition_equivariance(self):
        """Test 3: T(g * s, g * a) == g * T(s, a)."""
        env = GridNavigationEnv(size=13)
        s = env.get_initial_state()
        
        for g in range(NUM_GROUP_ELEMENTS):
            gs = env.transform_state(s, g)
            for a in range(NUM_ACTIONS):
                next_s, r, d, _ = env.step(s, a)
                g_next_s = env.transform_state(next_s, g)
                
                ga = ACTION_PERM[g, a]
                next_gs, gr, gd, _ = env.step(gs, ga)
                
                self.assertEqual(r, gr, f"Reward mismatch for g={g}, a={a}")
                self.assertEqual(d, gd, f"Done mismatch for g={g}, a={a}")
                self.assertEqual(g_next_s[0], next_gs[0], f"Next agent pos mismatch for g={g}, a={a}")

    def test_canonnet_policy_equivariance_and_value_invariance(self):
        """Test 4 & 5: CanonNet exact policy equivariance (E_pi < 1e-5) and value invariance (E_V < 1e-5)."""
        torch.manual_seed(42)
        model = CanonicalD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13)
        
        # Create randomized test batch of states
        env = GridNavigationEnv(size=13)
        states = []
        for r in range(2, 6):
            s = ((r, r + 1), env.obstacles, env.goal, 13)
            states.append(env.state_to_tensor(s))
        batch_tensors = torch.cat(states, dim=0)
        
        metrics = measure_network_equivariance(model, batch_tensors)
        self.assertLess(metrics["max_policy_equiv_error"], 1e-5, f"Policy equiv error too large: {metrics}")
        self.assertLess(metrics["max_value_invar_error"], 1e-5, f"Value invar error too large: {metrics}")

    def test_finite_budget_mcts_equivariance(self):
        """Test 6: Finite-budget MCTS search produces exactly equivariant visit counts."""
        torch.manual_seed(42)
        model = CanonicalD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13)
        env = GridNavigationEnv(size=13)
        s = env.get_initial_state()
        
        mcts = OrbitCanonicalMCTS(model=model, num_simulations=10, c_puct=1.5)
        pi_s = mcts.search(s, env, temperature=1.0)
        
        for g in range(NUM_GROUP_ELEMENTS):
            gs = env.transform_state(s, g)
            pi_gs = mcts.search(gs, env, temperature=1.0)
            
            perm_g = ACTION_PERM[g]
            expected_pi_gs = np.zeros(NUM_ACTIONS, dtype=np.float32)
            expected_pi_gs[perm_g] = pi_s
            
            diff = np.max(np.abs(pi_gs - expected_pi_gs))
            self.assertLess(diff, 1e-4, f"MCTS not equivariant for g={g}, diff={diff}")

    def test_stabilizer_symmetry_case(self):
        """Test 7: Symmetric state with non-trivial stabilizer (Stab size > 1)."""
        # Create a cross-symmetric obstacle pattern: center (6, 6)
        sym_obs = {(5, 6), (7, 6), (6, 5), (6, 7)}
        env = GridNavigationEnv(size=13, obstacles=sym_obs)
        s = ((6, 6), env.obstacles, (11, 11), 13)
        s_np = env.state_to_numpy(s)
        
        canon_grid, kappa, stab = canonicalize_state(s_np)
        self.assertGreater(len(stab), 1, f"Stabilizer size should be > 1 for symmetric state, got {len(stab)}")
        
        model = CanonicalD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13)
        s_t = env.state_to_tensor(s)
        metrics = measure_network_equivariance(model, s_t)
        self.assertLess(metrics["max_policy_equiv_error"], 1e-5, f"Policy equiv error on symmetric state: {metrics}")

    def test_feasibility_shield_zero_collision_prob(self):
        """Test 8: Feasibility shield assigns zero probability to dangerous actions."""
        raw_probs = np.array([0.125] * 8, dtype=np.float32)
        safe_actions = [0, 2, 4] # Up, Left, Up-Left
        
        shielded = apply_feasibility_shield(raw_probs, safe_actions)
        for a in range(8):
            if a not in safe_actions:
                self.assertEqual(shielded[a], 0.0, f"Unsafe action {a} received non-zero probability!")
        self.assertAlmostEqual(np.sum(shielded), 1.0, places=5)

if __name__ == "__main__":
    unittest.main()
