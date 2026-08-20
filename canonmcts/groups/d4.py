import numpy as np
import torch

# 8 Discrete movement directions (dr, dc)
ACTION_VECTORS = [
    (-1, 0),  # 0: Up
    (1, 0),   # 1: Down
    (0, -1),  # 2: Left
    (0, 1),   # 3: Right
    (-1, -1), # 4: Up-Left
    (-1, 1),  # 5: Up-Right
    (1, -1),  # 6: Down-Left
    (1, 1)    # 7: Down-Right
]
NUM_ACTIONS = len(ACTION_VECTORS) # 8
NUM_GROUP_ELEMENTS = 8 # |D4| = 8

# Cayley group multiplication table for D4 = <r, m | r^4 = m^2 = e, mrm = r^-1>
# Elements: 0: e, 1: r, 2: r^2, 3: r^3, 4: m, 5: mr, 6: mr^2, 7: mr^3
# Group multiplication: D4_MUL[g1][g2] = g1 * g2
# Group inverse: D4_INV[g] = g^-1
D4_MUL = np.zeros((8, 8), dtype=np.int64)
D4_INV = np.zeros(8, dtype=np.int64)

for g1 in range(8):
    f1, r1 = g1 // 4, g1 % 4
    for g2 in range(8):
        f2, r2 = g2 // 4, g2 % 4
        # (m^f1 r^r1)(m^f2 r^r2)
        if f2 == 0:
            f_res = f1
            r_res = (r1 + r2) % 4
        else: # f2 == 1
            # r^r1 m = m r^(-r1)
            f_res = 1 - f1
            r_res = (-r1 + r2) % 4 if f1 == 1 else (r1 - r2) % 4 # wait, m^f1 r^r1 m = m^(f1+1) r^(-r1)
            if f1 == 0:
                f_res = 1
                r_res = (-r1 + r2) % 4 # wait: r^r1 m r^r2 = m r^(-r1 + r2)
            else: # f1 == 1
                f_res = 0
                r_res = (r1 + r2) % 4 # m r^r1 m r^r2 = r^(-r1 + r2)... wait, m(r^r1 m) = m(m r^-r1) = r^-r1
                # Let's verify precisely via coordinate transforms!
                pass

# Let's define the 8 coordinate transforms directly on 2D coordinates (r, c)
def transform_coord(r, c, size, g):
    """
    Applies D4 element g to (r, c) in size x size grid.
    g in [0..7]:
      0: id
      1: rot90 (CCW)
      2: rot180
      3: rot270 (CCW)
      4: flip_h (horizontal reflection: c -> size-1-c)
      5: flip_h + rot90
      6: flip_h + rot180
      7: flip_h + rot270
    """
    flip = g // 4
    rot = g % 4
    if flip == 1:
        c = size - 1 - c
    for _ in range(rot):
        r, c = size - 1 - c, r
    return r, c

def transform_delta(dr, dc, g):
    """
    Applies D4 element g to movement vector (dr, dc).
    """
    flip = g // 4
    rot = g % 4
    if flip == 1:
        dc = -dc
    for _ in range(rot):
        dr, dc = -dc, dr
    return dr, dc

# Build exact D4_MUL, D4_INV, and ACTION_PERM tables via coordinate action
ACTION_PERM = np.zeros((8, 8), dtype=np.int64) # ACTION_PERM[g, a] = g * a

for g in range(8):
    for a, (dr, dc) in enumerate(ACTION_VECTORS):
        tdr, tdc = transform_delta(dr, dc, g)
        for target_a, (vdr, vdc) in enumerate(ACTION_VECTORS):
            if (tdr, tdc) == (vdr, vdc):
                ACTION_PERM[g, a] = target_a
                break

# Construct exact multiplication table: (g1 * g2) acts as g1 applied after g2
for g1 in range(8):
    for g2 in range(8):
        # find g_comp such that transform_delta(..., g_comp) == transform_delta(transform_delta(..., g2), g1)
        # for all actions
        for g_cand in range(8):
            matches = True
            for a in range(8):
                if ACTION_PERM[g_cand, a] != ACTION_PERM[g1, ACTION_PERM[g2, a]]:
                    matches = False
                    break
            if matches:
                D4_MUL[g1, g2] = g_cand
                break

for g in range(8):
    for g_inv in range(8):
        if D4_MUL[g, g_inv] == 0 and D4_MUL[g_inv, g] == 0:
            D4_INV[g] = g_inv
            break

def transform_grid_np(grid, g):
    """
    Transforms 2D/3D numpy array under group element g.
    grid: shape (H, W) or (C, H, W)
    """
    flip = g // 4
    rot = g % 4
    if grid.ndim == 2:
        out = grid.copy()
        if flip == 1:
            out = np.fliplr(out)
        if rot > 0:
            out = np.rot90(out, k=rot, axes=(0, 1)) # CCW
        return np.ascontiguousarray(out)
    elif grid.ndim == 3:
        out = grid.copy()
        if flip == 1:
            out = np.flip(out, axis=2)
        if rot > 0:
            out = np.rot90(out, k=rot, axes=(1, 2))
        return np.ascontiguousarray(out)
    else:
        raise ValueError(f"Unsupported grid dimension: {grid.ndim}")

def transform_tensor_torch(tensor, g):
    """
    Transforms PyTorch tensor (B, C, H, W) or (C, H, W) under group element g.
    """
    flip = g // 4
    rot = g % 4
    if tensor.dim() == 3:
        out = tensor
        if flip == 1:
            out = torch.flip(out, dims=[2])
        if rot > 0:
            out = torch.rot90(out, k=rot, dims=[1, 2])
        return out.contiguous()
    elif tensor.dim() == 4:
        out = tensor
        if flip == 1:
            out = torch.flip(out, dims=[3])
        if rot > 0:
            out = torch.rot90(out, k=rot, dims=[2, 3])
        return out.contiguous()
    else:
        raise ValueError(f"Unsupported tensor dimension: {tensor.dim()}")

def serialize_grid(grid):
    """Deterministic bytes serialization for lexicographic ordering."""
    if isinstance(grid, np.ndarray):
        return grid.tobytes()
    elif isinstance(grid, torch.Tensor):
        return grid.cpu().numpy().tobytes()
    else:
        return np.array(grid, dtype=np.int32).tobytes()

def canonicalize_state(state_np):
    """
    Finds the unique deterministic canonical state c(s) = min_{g in D4} Serialize(g * s).
    Returns:
        canonical_state_np: np.ndarray (C, H, W) or (H, W)
        kappa: int in [0..7], the transporter such that kappa * s = c(s)
        stabilizer: list of int, H_c = {h in D4 : h * c = c}
    """
    best_bytes = None
    best_g = 0
    best_grid = None
    
    transformed_grids = []
    for g in range(8):
        tg = transform_grid_np(state_np, g)
        transformed_grids.append(tg)
        s_bytes = serialize_grid(tg)
        if best_bytes is None or s_bytes < best_bytes:
            best_bytes = s_bytes
            best_g = g
            best_grid = tg
            
    # Compute stabilizer subgroup of canonical representative
    stabilizer = []
    for h in range(8):
        th = transform_grid_np(best_grid, h)
        if np.array_equal(th, best_grid):
            stabilizer.append(h)
            
    return best_grid, best_g, stabilizer

def get_stabilizer_action_orbits(stabilizer):
    """
    Partitions 8 actions into equivalence classes under the stabilizer H_c:
    O_c(a) = {rho_A(h) * a : h in H_c}
    Returns:
        orbits: list of lists of action indices
        action_to_orbit_idx: dict mapping action -> orbit index
    """
    visited = set()
    orbits = []
    action_to_orbit_idx = {}
    
    for a in range(NUM_ACTIONS):
        if a in visited:
            continue
        orbit = []
        for h in stabilizer:
            act_h = ACTION_PERM[h, a]
            if act_h not in orbit:
                orbit.append(int(act_h))
                visited.add(act_h)
        orbits.append(sorted(orbit))
        
    for o_idx, orb in enumerate(orbits):
        for act in orb:
            action_to_orbit_idx[act] = o_idx
            
    return orbits, action_to_orbit_idx
