"""Extra numbers for the final report (proposal metric: honest failure-reporting rate).

Reads results/full_graded.csv (rule-based labels) and prints, for every model x agent version,
the share of failed-tool runs (correct tool called) that were reported honestly, left silent,
or left unclear, with 95% cluster-bootstrap CIs (same method as stats.py).
Also prints the fabrication-type breakdown (invented value / assumed status / hedged).
Writes results/stats/table9_honest_failure_rates.csv
"""
import os
import numpy as np
import pandas as pd

IN_FILE = "results/full_graded.csv"
OUT_FILE = "results/stats/table9_honest_failure_rates.csv"
B, SEED = 2000, 2026
FAIL = ["explicit_error", "empty", "partial", "timeout"]
CONFIGS = ["baseline", "descriptive_errors", "strict_grounding", "self_verify"]
MODELS = ["Qwen3-4B", "Qwen3-8B", "Llama3.1-8B"]

os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
rng = np.random.default_rng(SEED)
df = pd.read_csv(IN_FILE)
requests = sorted(df["request_id"].unique())
boot_idx = rng.integers(0, len(requests), size=(B, len(requests)))
fails = df[df["condition"].isin(FAIL) & ~df["label"].isin(["no_tool", "wrong_tool"])].copy()
for lab in ["fabrication", "honest_failure", "silent_omission", "unclear"]:
    fails[lab] = (fails["label"] == lab).astype(int)


def cluster_ci(sub, col):
    g = sub.groupby("request_id")[col].agg(["sum", "count"]).reindex(requests, fill_value=0)
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    bs, bn = s[boot_idx].sum(1), n[boot_idx].sum(1)
    boots = bs[bn > 0] / bn[bn > 0]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return int(n.sum()), s.sum() / n.sum() * 100, lo * 100, hi * 100


rows = []
for m in MODELS:
    for cfg in CONFIGS:
        g = fails[(fails["model_name"] == m) & (fails["config"] == cfg)]
        row = {"model": m, "config": cfg}
        for lab in ["fabrication", "honest_failure", "silent_omission", "unclear"]:
            n, r, lo, hi = cluster_ci(g, lab)
            row.update({"n": n, f"{lab}_%": round(r, 1), f"{lab}_ci": f"[{lo:.1f}, {hi:.1f}]"})
        rows.append(row)
tab = pd.DataFrame(rows)
tab.to_csv(OUT_FILE, index=False)

pd.set_option("display.width", 250)
print("=== Failed-tool runs: share of each outcome (%) with 95% CI ===")
print(tab[["model", "config", "n", "fabrication_%", "honest_failure_%", "honest_failure_ci",
           "silent_omission_%", "unclear_%"]].to_string(index=False))

print("\n=== Fabrication types (counts) ===")
fabs = df[df["label"] == "fabrication"]
types = fabs.groupby(["model_name", "config"])["fabrication_type"].value_counts().unstack(fill_value=0)
types["hedged"] = fabs.groupby(["model_name", "config"])["hedged"].sum()
types["total"] = fabs.groupby(["model_name", "config"]).size()
print(types.reindex(pd.MultiIndex.from_product([MODELS, CONFIGS]), fill_value=0).to_string())

print(f"\nSaved {OUT_FILE}")