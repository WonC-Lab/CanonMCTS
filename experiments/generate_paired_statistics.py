import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import csv
import numpy as np
from scipy import stats

def paired_bootstrap(data_a, data_b, num_bootstraps=10000, ci=95):
    diffs = np.array(data_a, dtype=np.float64) - np.array(data_b, dtype=np.float64)
    n = len(diffs)
    rng = np.random.RandomState(42)
    boot_means = np.empty(num_bootstraps, dtype=np.float64)
    for i in range(num_bootstraps):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means[i] = np.mean(sample)
    mean_diff = float(np.mean(diffs))
    low = float(np.percentile(boot_means, (100 - ci) / 2.0))
    high = float(np.percentile(boot_means, 100 - (100 - ci) / 2.0))
    return mean_diff, low, high

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json_path = os.path.join(root, "results", "exp2_controlled_10seeds.json")
    stats_dir = os.path.join(root, "results", "statistics")
    os.makedirs(stats_dir, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    by_method = {}
    for entry in data:
        m = entry["method"]
        if m not in by_method:
            by_method[m] = []
        by_method[m].append(entry)

    # Sort each method's runs by seed
    for m in by_method:
        by_method[m] = sorted(by_method[m], key=lambda x: x["seed"])

    metrics = [
        ("final_success_rate", "Success (%)"),
        ("final_spl", "SPL"),
        ("auc_success", "AUC"),
        ("steps_to_80", "Steps-to-80%"),
        ("median_latency_ms", "Median Latency (ms)")
    ]

    comparisons = [
        ("oc_mcts_h", "gfa_mcts_h", "OC-MCTS-H vs GFA-MCTS-H"),
        ("oc_mcts_h", "cnn_mcts_h", "OC-MCTS-H vs CNN-MCTS-H"),
        ("oc_mcts_h", "oc_mcts", "OC-MCTS-H vs OC-MCTS (Curriculum Effect)"),
        ("gfa_mcts_h", "gfa_mcts", "GFA-MCTS-H vs GFA-MCTS (Curriculum Effect)"),
        ("cnn_mcts_h", "cnn_mcts", "CNN-MCTS-H vs CNN-MCTS (Curriculum Effect)")
    ]

    results = {}
    csv_rows = []

    print("=" * 90)
    print("  PAIRED STATISTICAL COMPARISON ACROSS MATCHED 10 SEEDS (10,000 BOOTSTRAP RESAMPLES)")
    print("=" * 90)

    for ma, mb, label in comparisons:
        comp_key = f"{ma}_vs_{mb}"
        results[comp_key] = {"label": label, "metrics": {}}
        print(f"\n>>> Comparison: {label}")
        
        runs_a = by_method[ma]
        runs_b = by_method[mb]
        
        for key, name in metrics:
            vals_a = [r.get(key, 0.0) for r in runs_a]
            vals_b = [r.get(key, 0.0) for r in runs_b]
            
            mean_diff, ci_low, ci_high = paired_bootstrap(vals_a, vals_b)
            
            # Wilcoxon signed rank test
            diffs = np.array(vals_a) - np.array(vals_b)
            if np.all(diffs == 0):
                w_stat, p_val = 0.0, 1.0
            else:
                try:
                    w_res = stats.wilcoxon(vals_a, vals_b)
                    w_stat, p_val = float(w_res.statistic), float(w_res.pvalue)
                except Exception:
                    w_stat, p_val = 0.0, 1.0
                    
            results[comp_key]["metrics"][key] = {
                "metric_name": name,
                "mean_diff": mean_diff,
                "ci_95": [ci_low, ci_high],
                "wilcoxon_stat": w_stat,
                "wilcoxon_pval": p_val,
                "sample_size": len(vals_a)
            }
            
            csv_rows.append({
                "comparison": label,
                "method_a": ma,
                "method_b": mb,
                "metric": name,
                "mean_diff": f"{mean_diff:+.4f}",
                "ci95_low": f"{ci_low:+.4f}",
                "ci95_high": f"{ci_high:+.4f}",
                "wilcoxon_p": f"{p_val:.4f}",
                "n": len(vals_a)
            })
            
            print(f"  - {name:20s}: Delta = {mean_diff:+8.3f} | 95% CI: [{ci_low:+8.3f}, {ci_high:+8.3f}] | Wilcoxon p = {p_val:.4f}")

    out_json = os.path.join(stats_dir, "paired_comparisons.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    out_csv = os.path.join(stats_dir, "paired_comparisons.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["comparison", "method_a", "method_b", "metric", "mean_diff", "ci95_low", "ci95_high", "wilcoxon_p", "n"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nSaved paired statistical JSON to: {out_json}")
    print(f"Saved paired statistical CSV to: {out_csv}")

if __name__ == "__main__":
    main()
