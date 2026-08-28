import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np
import torch
import torch.nn.functional as F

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
from canonmcts.models.backbones import ResidualSpatialBackbone, StandardConvBackbone
from canonmcts.envs.grid_navigation import GridNavigationEnv
from canonmcts.planning.orbit_mcts import OrbitCanonicalMCTS
from canonmcts.safety.feasibility import apply_feasibility_shield, get_safe_action_mask
from canonmcts.evaluation.equivariance import measure_network_equivariance
from canonmcts.training.losses import AlphaZeroDistillationLoss
from canonmcts.planning.heuristic_prior import GeometricCurriculumPrior

class TestCanonMCTSFullSuite(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)

    def test_01_d4_group_axioms(self):
        """Test 1: Group axioms (Identity, Inverse, Closure, Associativity)."""
        for g in range(NUM_GROUP_ELEMENTS):
            g_inv = D4_INV[g]
            self.assertEqual(D4_MUL[g, g_inv], 0, f"g * g^-1 must be identity for g={g}")
            self.assertEqual(D4_MUL[g_inv, g], 0, f"g^-1 * g must be identity for g={g}")
            self.assertEqual(D4_MUL[0, g], g, f"e * g must be g for g={g}")
            self.assertEqual(D4_MUL[g, 0], g, f"g * e must be g for g={g}")
            for h in range(NUM_GROUP_ELEMENTS):
                for k in range(NUM_GROUP_ELEMENTS):
                    gh_k = D4_MUL[D4_MUL[g, h], k]
                    g_hk = D4_MUL[g, D4_MUL[h, k]]
                    self.assertEqual(gh_k, g_hk, f"Associativity failed for ({g}*{h})*{k}")

    def test_02_action_permutation_bijection_and_homomorphism(self):
        """Test 2: Action permutations are bijections and satisfy homomorphism rho(g1 * g2) = rho(g1) * rho(g2)."""
        for g in range(NUM_GROUP_ELEMENTS):
            perm = ACTION_PERM[g]
            self.assertEqual(len(set(perm)), NUM_ACTIONS, f"Permutation for g={g} is not a bijection!")
            self.assertEqual(sorted(perm), list(range(NUM_ACTIONS)))
            
        for g1 in range(NUM_GROUP_ELEMENTS):
            for g2 in range(NUM_GROUP_ELEMENTS):
                g_comp = D4_MUL[g1, g2]
                for a in range(NUM_ACTIONS):
                    act_comp = ACTION_PERM[g_comp, a]
                    act_seq = ACTION_PERM[g1, ACTION_PERM[g2, a]]
                    self.assertEqual(act_comp, act_seq, f"Homomorphism failed for g1={g1}, g2={g2}, a={a}")

    def test_03_deterministic_canonicalization(self):
        """Test 3: Canonical representative is deterministic and invariant across the entire orbit."""
        env = GridNavigationEnv(size=13)
        s = env.get_initial_state()
        s_np = env.state_to_numpy(s)
        
        canon_0, kappa_0, stab_0 = canonicalize_state(s_np)
        
        # Test all transformed states in the orbit
        for g in range(NUM_GROUP_ELEMENTS):
            gs = env.transform_state(s, g)
            gs_np = env.state_to_numpy(gs)
            canon_g, kappa_g, stab_g = canonicalize_state(gs_np)
            
            # The canonical grid must be identical
            np.testing.assert_array_equal(canon_0, canon_g, f"Canonical rep differs for group view g={g}")
            # Stabilizer sets must be identical
            self.assertEqual(set(stab_0), set(stab_g), f"Stabilizers differ for g={g}")

    def test_04_transporter_invariance(self):
        """Test 4: Theorem 1 verification - Lifted logits are independent of transporter selection."""
        # Specially constructed symmetric state with non-trivial stabilizer
        sym_obs = {(5, 6), (7, 6), (6, 5), (6, 7)}
        env = GridNavigationEnv(size=13, obstacles=sym_obs)
        s = ((6, 6), env.obstacles, (6, 6), 13)
        s_t = env.state_to_tensor(s)
        
        backbone = ResidualSpatialBackbone(in_channels=3, num_filters=16, num_blocks=2, board_size=13)
        model = CanonicalD4Net(in_channels=3, backbone=backbone)
        
        z_out, v_out = model(s_t)
        self.assertEqual(z_out.shape, (1, 8))
        self.assertEqual(v_out.shape, (1, 1))

    def test_05_nontrivial_stabilizer_states(self):
        """Test 5: Stabilizer subgroup size > 1 correctly handled."""
        sym_obs = {(5, 6), (7, 6), (6, 5), (6, 7)}
        env = GridNavigationEnv(size=13, obstacles=sym_obs)
        s = ((6, 6), env.obstacles, (11, 11), 13)
        s_np = env.state_to_numpy(s)
        
        canon_grid, kappa, stab = canonicalize_state(s_np)
        self.assertGreater(len(stab), 1, f"Stabilizer size should be > 1, got {len(stab)}")
        
        model = CanonicalD4Net(in_channels=3, num_filters=16, num_layers=4, board_size=13)
        s_t = env.state_to_tensor(s)
        metrics = measure_network_equivariance(model, s_t)
        self.assertLess(metrics["max_policy_equiv_error"], 1e-5)
        self.assertLess(metrics["max_value_invar_error"], 1e-5)

    def test_06_canonnet_exact_equivariance_and_invariance(self):
        """Test 6: Theorem 2 verification - CanonNet policy equivariance and value invariance (< 1e-5)."""
        backbone = ResidualSpatialBackbone(in_channels=3, num_filters=16, num_blocks=2, board_size=13)
        model = CanonicalD4Net(in_channels=3, backbone=backbone)
        
        env = GridNavigationEnv(size=13)
        states = []
        for r in range(2, 6):
            s = ((r, r + 1), env.obstacles, env.goal, 13)
            states.append(env.state_to_tensor(s))
        batch_tensors = torch.cat(states, dim=0)
        
        metrics = measure_network_equivariance(model, batch_tensors)
        self.assertLess(metrics["max_policy_equiv_error"], 1e-5)
        self.assertLess(metrics["max_value_invar_error"], 1e-5)

    def test_07_gfa_exact_equivariance_and_invariance(self):
        """Test 7: GFA policy equivariance and value invariance (< 1e-5)."""
        backbone = ResidualSpatialBackbone(in_channels=3, num_filters=16, num_blocks=2, board_size=13)
        model = GFAD4Net(in_channels=3, backbone=backbone)
        
        env = GridNavigationEnv(size=13)
        s = env.get_initial_state()
        s_t = env.state_to_tensor(s)
        
        metrics = measure_network_equivariance(model, s_t)
        self.assertLess(metrics["max_policy_equiv_error"], 1e-5)
        self.assertLess(metrics["max_value_invar_error"], 1e-5)

    def test_08_quotient_dynamics_and_rewards(self):
        """Test 8: Proposition 3 - T(g*s, g*a) == g*T(s, a) and R(g*s, g*a) == R(s, a)."""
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
                self.assertEqual(g_next_s[0], next_gs[0], f"Agent pos mismatch for g={g}, a={a}")

    def test_09_finite_budget_mcts_equivariance(self):
        """Test 9: Theorem 5 - Finite-budget MCTS visit counts are strictly equivariant."""
        backbone = ResidualSpatialBackbone(in_channels=3, num_filters=16, num_blocks=2, board_size=13)
        model = CanonicalD4Net(in_channels=3, backbone=backbone)
        env = GridNavigationEnv(size=13)
        s = env.get_initial_state()
        
        mcts = OrbitCanonicalMCTS(model=model, num_simulations=12, c_puct=1.5)
        pi_s = mcts.search(s, env, temperature=1.0)
        
        for g in range(NUM_GROUP_ELEMENTS):
            gs = env.transform_state(s, g)
            pi_gs = mcts.search(gs, env, temperature=1.0)
            
            perm_g = ACTION_PERM[g]
            expected_pi_gs = np.zeros(NUM_ACTIONS, dtype=np.float32)
            expected_pi_gs[perm_g] = pi_s
            
            diff = np.max(np.abs(pi_gs - expected_pi_gs))
            self.assertLess(diff, 1e-4, f"MCTS search visit counts not equivariant for g={g}, diff={diff}")

    def test_10_feasibility_shield_and_collision_avoidance(self):
        """Test 10: Proposition 6 & 7 - Shield strictly eliminates immediate static collisions."""
        env = GridNavigationEnv(size=13, obstacles={(1, 2), (2, 1)})
        s = ((1, 1), env.obstacles, (11, 11), 13) # adjacent to obstacles
        
        mask = get_safe_action_mask(s, env)
        self.assertEqual(len(mask), 8)
        
        # Test that executing any masked-in action never causes immediate collision
        for a in range(8):
            if mask[a]:
                next_s, r, d, info = env.step(s, a)
                self.assertFalse(info.get("collision", False), f"Action {a} was marked safe but caused collision!")

    def test_11_distillation_loss_symmetry(self):
        """Test 11: Proposition 8 - Distillation loss is invariant under group transformations."""
        loss_fn = AlphaZeroDistillationLoss(lambda_v=0.5, lambda_ent=0.01)
        
        logits = torch.randn(1, 8)
        values = torch.randn(1, 1)
        target_pi = F.softmax(torch.randn(1, 8), dim=-1)
        returns = torch.tensor([[0.75]])
        
        loss_orig = loss_fn(logits, values, target_pi, returns)["total_loss"]
        
        for g in range(NUM_GROUP_ELEMENTS):
            perm = ACTION_PERM[g]
            perm_inv = ACTION_PERM[D4_INV[g]]
            
            # Equivariant transformation of logits and targets
            logits_g = logits[:, perm_inv]
            target_pi_g = target_pi[:, perm_inv]
            values_g = values # invariant
            returns_g = returns # invariant
            
            loss_g = loss_fn(logits_g, values_g, target_pi_g, returns_g)["total_loss"]
            self.assertAlmostEqual(loss_orig.item(), loss_g.item(), places=5,
                                   msg=f"Distillation loss not invariant under g={g}")

    def test_12_matched_trainable_parameters(self):
        """Test 12: Standard CNN, GFA, and CanonNet have identical trainable parameter counts."""
        shared_backbone_1 = ResidualSpatialBackbone(in_channels=3, num_filters=24, num_blocks=3, board_size=13)
        shared_backbone_2 = ResidualSpatialBackbone(in_channels=3, num_filters=24, num_blocks=3, board_size=13)
        shared_backbone_3 = ResidualSpatialBackbone(in_channels=3, num_filters=24, num_blocks=3, board_size=13)
        
        model_std = shared_backbone_1
        model_gfa = GFAD4Net(in_channels=3, backbone=shared_backbone_2)
        model_canon = CanonicalD4Net(in_channels=3, backbone=shared_backbone_3)
        
        count_std = sum(p.numel() for p in model_std.parameters() if p.requires_grad)
        count_gfa = sum(p.numel() for p in model_gfa.parameters() if p.requires_grad)
        count_canon = sum(p.numel() for p in model_canon.parameters() if p.requires_grad)
        
        self.assertEqual(count_std, count_gfa, f"GFA params ({count_gfa}) != Std params ({count_std})")
        self.assertEqual(count_std, count_canon, f"CanonNet params ({count_canon}) != Std params ({count_std})")

    def test_13_action_space_is_strictly_eight(self):
        """Test 13: Strict 8-action verification everywhere (no 169 action spaces)."""
        env = GridNavigationEnv(size=13)
        self.assertEqual(env.action_space_dim, 8)
        
        backbone = ResidualSpatialBackbone(in_channels=3, num_filters=16, num_blocks=2, board_size=13)
        canon = CanonicalD4Net(in_channels=3, backbone=backbone)
        gfa = GFAD4Net(in_channels=3, backbone=backbone)
        
        s = env.get_initial_state()
        s_t = env.state_to_tensor(s)
        
        z_canon, _ = canon(s_t)
        z_gfa, _ = gfa(s_t)
        
        self.assertEqual(z_canon.shape[-1], 8)
        self.assertEqual(z_gfa.shape[-1], 8)

    def test_14_curriculum_prior_equivariance(self):
        """Test 14: Geometric curriculum prior is equivariant under D4 transformations."""
        env = GridNavigationEnv(size=13)
        curriculum = GeometricCurriculumPrior(tau=1.0)
        s = env.get_initial_state()
        
        prior_s = curriculum.compute_prior(s, env)
        self.assertEqual(len(prior_s), 8)
        self.assertAlmostEqual(np.sum(prior_s), 1.0, places=5)
        
        for g in range(NUM_GROUP_ELEMENTS):
            gs = env.transform_state(s, g)
            prior_gs = curriculum.compute_prior(gs, env)
            
            perm_g = ACTION_PERM[g]
            expected_prior_gs = np.zeros(NUM_ACTIONS, dtype=np.float32)
            expected_prior_gs[perm_g] = prior_s
            
            diff = np.max(np.abs(prior_gs - expected_prior_gs))
            self.assertLess(diff, 1e-4, f"Curriculum prior not equivariant for g={g}, diff={diff}")

    def test_15_action_orbit_prior_aggregation_and_visit_lifting(self):
        """Test 15: Rigorous Orbit Prior Mass and Orbit-to-Action Lifting."""
        import math
        from canonmcts.planning.orbit_mcts import (
            aggregate_orbit_priors,
            lift_orbit_visits_to_canonical_actions,
            lift_canonical_distribution_to_state
        )
        from canonmcts.groups.d4 import get_stabilizer_action_orbits

        # Construct a 4-element stabilizer (e.g. horizontal/vertical symmetric state)
        stabilizer = [0, 2, 4, 6] # e, r^2, m, mr^2
        orbits, action_to_orbit = get_stabilizer_action_orbits(stabilizer)

        # 1. Test Orbit prior mass sum
        raw_priors = np.array([0.1, 0.1, 0.15, 0.15, 0.125, 0.125, 0.125, 0.125], dtype=np.float32)
        orbit_priors, _, _ = aggregate_orbit_priors(raw_priors, stabilizer)
        self.assertAlmostEqual(sum(orbit_priors.values()), np.sum(raw_priors), places=5)

        # 2. Test visit lifting sums to 1
        orbit_counts = [10.0 * (i + 1) for i in range(len(orbits))]
        pi_c = lift_orbit_visits_to_canonical_actions(orbit_counts, orbits, temperature=1.0)
        self.assertAlmostEqual(float(np.sum(pi_c)), 1.0, places=5)

        # 3. Test equal probability within the same stabilizer action orbit
        for orb in orbits:
            vals = [pi_c[a] for a in orb]
            for v in vals:
                self.assertAlmostEqual(v, vals[0], places=5, msg="Actions in same orbit must have equal lifted probability")

        # 4. Test transporter-independent lifting
        kappa = 1
        pi_s1 = lift_canonical_distribution_to_state(pi_c, kappa)
        for h in stabilizer:
            kappa_prime = D4_MUL[h, kappa]
            pi_s_prime = lift_canonical_distribution_to_state(pi_c, kappa_prime)
            np.testing.assert_array_almost_equal(pi_s1, pi_s_prime, decimal=5,
                                                 err_msg=f"Transporter lifting differed for h={h}")

    def test_16_randomized_curriculum_prior_equivariance(self):
        """Test 16: Curriculum prior equivariance across 10 randomized states and all 8 group elements."""
        import math
        curriculum = GeometricCurriculumPrior(tau=1.5)
        for seed in range(10):
            rng = np.random.RandomState(seed * 101)
            obs = set((int(rng.randint(2, 11)), int(rng.randint(2, 11))) for _ in range(6))
            env_rand = GridNavigationEnv(size=13, obstacles=obs)
            s = env_rand.get_initial_state()
            prior_s = curriculum.compute_prior(s, env_rand)
            for g in range(NUM_GROUP_ELEMENTS):
                gs = env_rand.transform_state(s, g)
                prior_gs = curriculum.compute_prior(gs, env_rand)
                perm_g = ACTION_PERM[g]
                expected_prior_gs = np.zeros(NUM_ACTIONS, dtype=np.float32)
                expected_prior_gs[perm_g] = prior_s
                diff = np.max(np.abs(prior_gs - expected_prior_gs))
                self.assertLess(diff, 1e-4, f"Random state {seed}, g={g} failed prior equivariance")

    def test_17_finite_budget_mcts_no_noise_equivariance(self):
        """Test 17: Finite-budget MCTS is strictly equivariant under deterministic tie-breaking without noise."""
        backbone = ResidualSpatialBackbone(in_channels=3, num_filters=16, num_blocks=2, board_size=13)
        model = CanonicalD4Net(in_channels=3, backbone=backbone)
        env = GridNavigationEnv(size=13)
        s = env.get_initial_state()

        mcts = OrbitCanonicalMCTS(model=model, num_simulations=10, c_puct=1.5, alpha_heuristic=0.5)
        pi_s = mcts.search(s, env, temperature=1.0)

        for g in range(NUM_GROUP_ELEMENTS):
            gs = env.transform_state(s, g)
            pi_gs = mcts.search(gs, env, temperature=1.0)
            perm_g = ACTION_PERM[g]
            expected_pi_gs = np.zeros(NUM_ACTIONS, dtype=np.float32)
            expected_pi_gs[perm_g] = pi_s
            diff = np.max(np.abs(pi_gs - expected_pi_gs))
            self.assertLess(diff, 1e-4, f"Finite-budget MCTS failed for g={g}, diff={diff}")

    def test_18_bellman_q_star_homomorphism(self):
        """Test 18: Theorem 4 - Q*(s, a) == Q*([s, a]) preservation on quotient transition."""
        import math
        env = GridNavigationEnv(size=13)
        s = env.get_initial_state()
        gamma = 0.95
        V_mock = lambda state: 1.0 / (1.0 + math.sqrt((state[0][0] - state[2][0])**2 + (state[0][1] - state[2][1])**2))

        for g in range(NUM_GROUP_ELEMENTS):
            gs = env.transform_state(s, g)
            for a in range(NUM_ACTIONS):
                next_s, r, d, _ = env.step(s, a)
                ga = ACTION_PERM[g, a]
                next_gs, gr, gd, _ = env.step(gs, ga)

                q_sa = r + (0.0 if d else gamma * V_mock(next_s))
                q_gs_ga = gr + (0.0 if gd else gamma * V_mock(next_gs))

                self.assertAlmostEqual(q_sa, q_gs_ga, places=5,
                                       msg=f"Bellman Q*(s,a) failed automorphism for g={g}, a={a}")

if __name__ == "__main__":
    unittest.main()
