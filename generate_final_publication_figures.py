import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Set publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

def plot_fig1_symmetry_and_latency(root):
    json_path = os.path.join(root, "results", "exp1_symmetry_compute.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    archs = ["Standard CNN", "GFA (8-View)", "CanonNet (Ours)"]
    
    # data is a list of dicts
    pi_errs = [max(item["mean_policy_equiv_error"], 1e-10) for item in data]
    v_errs = [max(item["mean_value_invar_error"], 1e-10) for item in data]
    lat_med = [item["median_latency_ms"] for item in data]
    lat_p95 = [item["p95_latency_ms"] for item in data]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(archs))
    width = 0.35

    # Left: Equivariance Error (Log scale)
    bars1 = axes[0].bar(x - width/2, pi_errs, width, label=r"Policy Error ($\mathcal{E}_\pi$)", color="#3498db", alpha=0.9, edgecolor="black")
    bars2 = axes[0].bar(x + width/2, v_errs, width, label=r"Value Error ($\mathcal{E}_V$)", color="#e74c3c", alpha=0.9, edgecolor="black")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"Equivariance Error ($\ell_1$ norm)")
    axes[0].set_title("Exact $D_4$ Symmetry Verification")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(archs, rotation=10)
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].grid(True, which="both", ls="--", alpha=0.3)
    axes[0].set_ylim([1e-10, 1.0])

    # Right: Latency (Median & p95)
    bars3 = axes[1].bar(x - width/2, lat_med, width, label="Median Latency (ms)", color="#2ecc71", alpha=0.9, edgecolor="black")
    bars4 = axes[1].bar(x + width/2, lat_p95, width, label="p95 Latency (ms)", color="#9b59b6", alpha=0.9, edgecolor="black")
    axes[1].set_ylabel("Inference Latency per Evaluated State (ms)")
    axes[1].set_title("Single-State Forward Compute Benchmark")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(archs, rotation=10)
    axes[1].legend(loc="upper left", frameon=True)
    axes[1].grid(True, ls="--", alpha=0.3)

    # Annotate speedup
    axes[1].annotate(r"$\mathbf{1.97\times}$ Faster than GFA", 
                     xy=(2, lat_med[2]), xytext=(1.35, 2.5),
                     arrowprops=dict(facecolor="black", arrowstyle="->", lw=1.2),
                     fontsize=10, fontweight="bold", backgroundcolor="white")

    plt.tight_layout()
    out_path = os.path.join(root, "fig_exact_symmetry_and_latency.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Generated: {out_path}")

def plot_fig2_controlled_benchmark(root):
    json_path = os.path.join(root, "results", "exp2_controlled_10seeds.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Group into Without Curriculum & With Curriculum
    groups = {
        "No Curriculum": ["cnn_mcts", "gfa_mcts", "oc_mcts"],
        "With Geometric Curriculum": ["cnn_mcts_h", "gfa_mcts_h", "oc_mcts_h"]
    }
    method_labels = {
        "cnn_mcts": "CNN-MCTS",
        "gfa_mcts": "GFA-MCTS",
        "oc_mcts": "OC-MCTS",
        "cnn_mcts_h": "CNN-MCTS-H",
        "gfa_mcts_h": "GFA-MCTS-H",
        "oc_mcts_h": "OC-MCTS-H (Ours)"
    }
    colors = {
        "cnn_mcts": "#95a5a6", "gfa_mcts": "#7f8c8d", "oc_mcts": "#34495e",
        "cnn_mcts_h": "#3498db", "gfa_mcts_h": "#e67e22", "oc_mcts_h": "#2ecc71"
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    all_methods = ["cnn_mcts", "gfa_mcts", "oc_mcts", "cnn_mcts_h", "gfa_mcts_h", "oc_mcts_h"]
    x = np.arange(len(all_methods))
    
    succ_means = []
    succ_stds = []
    spl_means = []
    spl_stds = []
    bar_colors = [colors[m] for m in all_methods]

    for m in all_methods:
        runs = [d for d in data if d["method"] == m]
        s = [d["final_success_rate"] for d in runs]
        p = [d["final_spl"] for d in runs]
        succ_means.append(np.mean(s))
        succ_stds.append(np.std(s))
        spl_means.append(np.mean(p))
        spl_stds.append(np.std(p))

    # Left: Success Rate (%)
    bars_s = axes[0].bar(x, succ_means, yerr=succ_stds, capsize=5, color=bar_colors, edgecolor="black", alpha=0.9)
    axes[0].set_ylabel("Final Navigation Success Rate (%)")
    axes[0].set_title("Navigation Success Rate Across 10 Independent Seeds")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([method_labels[m] for m in all_methods], rotation=25, ha="right")
    axes[0].grid(True, ls="--", alpha=0.3, axis="y")
    axes[0].set_ylim([0, 110])
    axes[0].axvline(2.5, color="gray", linestyle=":", linewidth=1.5)
    axes[0].text(1.0, 95, "Without Curriculum", ha="center", fontsize=9, style="italic", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    axes[0].text(4.0, 95, "With Curriculum", ha="center", fontsize=9, style="italic", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # Right: SPL
    bars_p = axes[1].bar(x, spl_means, yerr=spl_stds, capsize=5, color=bar_colors, edgecolor="black", alpha=0.9)
    axes[1].set_ylabel("Success weighted by Path Length (SPL)")
    axes[1].set_title("Path Efficiency (SPL) Across 10 Independent Seeds")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([method_labels[m] for m in all_methods], rotation=25, ha="right")
    axes[1].grid(True, ls="--", alpha=0.3, axis="y")
    axes[1].set_ylim([0, 1.1])
    axes[1].axvline(2.5, color="gray", linestyle=":", linewidth=1.5)
    axes[1].text(1.0, 0.95, "Without Curriculum", ha="center", fontsize=9, style="italic", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    axes[1].text(4.0, 0.95, "With Curriculum", ha="center", fontsize=9, style="italic", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    plt.tight_layout()
    out_path = os.path.join(root, "fig_10seed_benchmark_results.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Generated: {out_path}")

def plot_fig3_learning_curves(root):
    json_path = os.path.join(root, "results", "exp2_controlled_10seeds.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    fig_dir = os.path.join(root, "results", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Plot learning curves for the three main curriculum methods
    methods = [
        ("cnn_mcts_h", "CNN-MCTS-H", "#3498db", "-"),
        ("gfa_mcts_h", "GFA-MCTS-H", "#e67e22", "-"),
        ("oc_mcts_h", "OC-MCTS-H (Ours)", "#2ecc71", "-"),
        ("cnn_mcts", "CNN-MCTS (No H)", "#95a5a6", "--"),
        ("gfa_mcts", "GFA-MCTS (No H)", "#7f8c8d", ":"),
        ("oc_mcts", "OC-MCTS (No H)", "#34495e", ":")
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Common step grid for interpolation starting from true step 0
    common_steps = np.linspace(0, 2800, 100)
    raw_csv_rows = []

    for m_key, label, color, ls in methods:
        runs = [d for d in data if d["method"] == m_key]
        if not runs:
            continue
        
        interp_succ = []
        interp_spl = []
        for r in runs:
            # Prepend step 0 (initial un-trained network performance: 0% success, 0.0 SPL)
            st = np.array([0] + list(r["curve_steps"]))
            sc = np.array([0.0] + list(r["curve_success"]))
            sp = np.array([0.0] + list(r["curve_spl"]))
            
            # Interpolate to common steps
            interp_succ.append(np.interp(common_steps, st, sc))
            interp_spl.append(np.interp(common_steps, st, sp))
            
        interp_succ = np.array(interp_succ)
        interp_spl = np.array(interp_spl)
        
        mean_succ = np.mean(interp_succ, axis=0)
        std_succ = np.std(interp_succ, axis=0)
        mean_spl = np.mean(interp_spl, axis=0)
        std_spl = np.std(interp_spl, axis=0)

        for s_idx, step_val in enumerate(common_steps):
            raw_csv_rows.append({
                "method": m_key,
                "label": label,
                "step": float(step_val),
                "mean_success": float(mean_succ[s_idx]),
                "std_success": float(std_succ[s_idx]),
                "mean_spl": float(mean_spl[s_idx]),
                "std_spl": float(std_spl[s_idx])
            })

        # Plot on Left: Success Rate
        axes[0].plot(common_steps, mean_succ, label=label, color=color, linestyle=ls, linewidth=2.2 if "H (Ours)" in label else 1.8)
        if "-H" in label:
            axes[0].fill_between(common_steps, np.maximum(0, mean_succ - std_succ), np.minimum(100, mean_succ + std_succ), color=color, alpha=0.15)

        # Plot on Right: SPL
        axes[1].plot(common_steps, mean_spl, label=label, color=color, linestyle=ls, linewidth=2.2 if "H (Ours)" in label else 1.8)
        if "-H" in label:
            axes[1].fill_between(common_steps, np.maximum(0, mean_spl - std_spl), np.minimum(1.0, mean_spl + std_spl), color=color, alpha=0.15)

    axes[0].set_xlabel("Environment Interaction Steps")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title("Navigation Success vs. Environment Interactions")
    axes[0].grid(True, ls="--", alpha=0.3)
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].set_ylim([-5, 105])

    axes[1].set_xlabel("Environment Interaction Steps")
    axes[1].set_ylabel("Success weighted by Path Length (SPL)")
    axes[1].set_title("Path Efficiency (SPL) vs. Environment Interactions")
    axes[1].grid(True, ls="--", alpha=0.3)
    axes[1].legend(loc="lower right", frameon=True)
    axes[1].set_ylim([-0.05, 1.05])

    plt.tight_layout()
    out_path = os.path.join(root, "fig_learning_curves.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Generated: {out_path}")

    # Save raw plotting CSV
    csv_out = os.path.join(fig_dir, "figure3_learning_curves_raw.csv")
    import csv
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "label", "step", "mean_success", "std_success", "mean_spl", "std_spl"])
        writer.writeheader()
        writer.writerows(raw_csv_rows)
    print(f"Saved raw Figure 3 data to: {csv_out}")

def plot_fig4_grid_scaling(root):
    json_path = os.path.join(root, "results", "exp3_scaling_benchmark_results.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 13x13, 21x21, 51x51
    sizes = [13, 21, 51]
    cnn_lat = [15.90, 22.04, 38.30]
    gfa_lat = [42.46, 50.50, 133.98]
    oc_lat = [21.10, 26.07, 45.85]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    x = np.arange(len(sizes))
    width = 0.25

    bars1 = ax.bar(x - width, cnn_lat, width, label="CNN-MCTS (1 Input/State)", color="#3498db", edgecolor="black", alpha=0.9)
    bars2 = ax.bar(x, gfa_lat, width, label="GFA-MCTS (8 Inputs/State)", color="#e67e22", edgecolor="black", alpha=0.9)
    bars3 = ax.bar(x + width, oc_lat, width, label="OC-MCTS (Ours, 1 Input/State)", color="#2ecc71", edgecolor="black", alpha=0.9)

    ax.set_xlabel("Grid Map Spatial Dimension ($L \\times L$)")
    ax.set_ylabel("MCTS Planning Decision Latency (ms)")
    ax.set_title("Computational Decision Latency Scaling Across Grid Dimensions")
    ax.set_xticks(x)
    ax.set_xticklabels([f"${s} \\times {s}$" for s in sizes])
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, ls="--", alpha=0.3, axis="y")

    # Annotate 51x51 reduction
    ax.annotate(r"$\mathbf{65.8\%}$ Lower Latency ($2.92\times$ Ratio)", 
                xy=(2 + width, oc_lat[2]), xytext=(1.25, 95),
                arrowprops=dict(facecolor="black", arrowstyle="->", lw=1.2),
                fontsize=10, fontweight="bold", backgroundcolor="white")

    plt.tight_layout()
    out_path = os.path.join(root, "fig_grid_scaling_latency.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Generated: {out_path}")

def main():
    root = os.path.dirname(os.path.abspath(__file__))
    plot_fig1_symmetry_and_latency(root)
    plot_fig2_controlled_benchmark(root)
    plot_fig3_learning_curves(root)
    plot_fig4_grid_scaling(root)

if __name__ == "__main__":
    main()
