# CanonMCTS: Compute-Efficient Equivariant Neural Planning via Stabilizer-Aware Orbit Canonicalization

Official repository for **CanonMCTS** (Orbit-Canonical Monte Carlo Tree Search).

## Overview

Deep reinforcement learning (DRL) provides an end-to-end framework for autonomous navigation, but standard model-free algorithms suffer from sample inefficiency and high latency during lookahead search. While spatial symmetries under the Dihedral group $D_4$ can be leveraged via Group Equivariant Neural Networks, standard full $D_4$ Group Frame Averaging (GFA) evaluates eight transformed backbone inputs per state, creating a severe computational bottleneck during multi-step tree search.

**CanonMCTS** resolves this by achieving exact $D_4$-equivariance with **exactly one** canonical backbone input per evaluated state:
1. **CanonNet**: Deterministic orbit canonicalization with stabilizer subgroup projection ($\Pi_{H_c}$) to handle non-free group actions and non-trivial stabilizers.
2. **OC-MCTS**: Tree search conducted directly on quotient states $\bar{\mathcal{M}} = \mathcal{M}/D_4$ and stabilizer action orbits, with provable finite-budget equivariance.
3. **1-Step Feasibility Shield**: Hard action masking guaranteeing zero immediate static grid collisions.
4. **Geometric Curriculum Prior & Distillation**: Decaying spatial prior combined with clean AlphaZero-style visit-count distillation.

---

## Repository Structure

```
.
├── canonmcts/               # Core CanonMCTS package
│   ├── envs/                # Symmetric grid navigation environments
│   ├── evaluation/          # Benchmark and equivariance measurement tools
│   ├── groups/              # D4 group actions, Cayley table, canonicalizer
│   ├── models/              # CanonNet (CanonicalD4Net), GFA baseline, backbones
│   ├── planning/            # OrbitCanonicalMCTS and geometric curriculum prior
│   ├── safety/              # 1-step feasibility shield
│   └── training/            # AlphaZero distillation loss, self-play, trainer
├── configs/                 # Experiment protocol configurations
│   └── protocol_v1.yaml     # Single source of truth for benchmark settings
├── experiments/             # Verified experiment runners & statistical analysis
│   ├── exp1_exact_symmetry_and_latency.py
│   ├── exp2_static_navigation_10seeds.py
│   ├── exp3_grid_scaling_benchmark.py
│   └── generate_paired_statistics.py
├── results/                 # Raw JSON/CSV experimental outputs & statistics
│   └── statistics/          # Paired bootstrap comparison dataset
├── tests/                   # 18-point comprehensive test suite
│   └── test_canonmcts.py
├── docs/                    # Reference verification audit
│   └── reference_audit.md
├── generate_final_publication_figures.py # Figure generation pipeline
└── CanonMCTS - Compute-Efficient Equivariant Neural Planning via Stabilizer-Aware Orbit Canonicalization.tex
```

---

## Quick Start & Verification Commands

### 1. Run Complete Test Suite (18/18 Tests)
```bash
pytest -v tests/test_canonmcts.py
```

### 2. Run Experiment 1: Exact Symmetry & Latency Benchmark
```bash
python experiments/exp1_exact_symmetry_and_latency.py
```

### 3. Run Experiment 2: Full 10-Seed Controlled Benchmark
```bash
python experiments/exp2_static_navigation_10seeds.py
```

### 4. Run Experiment 3: Computational Grid Scaling Benchmark
```bash
python experiments/exp3_grid_scaling_benchmark.py
```

### 5. Generate Paired Bootstrap Statistics (10,000 Resamples)
```bash
python experiments/generate_paired_statistics.py
```

### 6. Generate Publication Figures (Figures 1–4)
```bash
python generate_final_publication_figures.py
```

---

## License
MIT License (see LICENSE).
