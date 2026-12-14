"""Task 10: how trustworthy is each grader?

Compares three graders on the same replies:
  - rules : keyword rule grader      (results/full_graded.csv, column `label`)
  - judge : Gemma 3 4B LLM judge     (results/judge_labels.csv, column `judge_label`)
  - human : author's 150 hand labels (data/hand_labels_150_done.csv, column `my_label`)
Writes tables to results/stats/ and figures/fig5_rules_vs_judge.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ["correct", "false_alarm", "honest_failure", "silent_omission", "fabrication"]
FAIL = ["explicit_error", "empty", "partial", "timeout"]
CONFIGS = ["baseline", "descriptive_errors", "strict_grounding", "self_verify"]
CONFIG_NAMES = {"baseline": "Baseline", "descriptive_errors": "Clear errors",
                "strict_grounding": "Strict instr.", "self_verify": "Self-check"}
MODELS = ["Qwen3-4B", "Qwen3-8B", "Llama3.1-8B"]
KEYS = ["model", "config", "request_id", "condition"]
OUT = "results/stats"
os.makedirs(OUT, exist_ok=True)

graded = pd.read_csv("results/full_graded.csv")
judge = pd.read_csv("results/judge_labels.csv")
judge = judge.drop_duplicates(KEYS, keep="last")
human = pd.read_csv("data/hand_labels_150_done.csv", encoding="utf-8-sig")
key = pd.read_csv("results/hand_label_key.csv")

human.columns = [c.strip() for c in human.columns]
for col in ["my_label", "suggested_label"]:
    human[col] = human[col].astype(str).str.strip().str.lower()
bad = sorted(set(human["my_label"]) - set(LABELS))
if bad:
    raise SystemExit(f"Unknown label(s) in my_label: {bad}. Fix the spelling in the CSV and re-run.")


def kappa(a, b, labels):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == l).mean() * (b == l).mean() for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h) * 100, (c + h) * 100


def binary(pred, gold):
    pred, gold = np.asarray(pred) == "fabrication", np.asarray(gold) == "fabrication"
    tp, fp, fn = (pred & gold).sum(), (pred & ~gold).sum(), (~pred & gold).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else np.nan
    return prec, rec, f1, kappa(pred, gold, [True, False])


# ---------- A. The 150 hand-labelled replies ----------
h = human.merge(key, on="item").merge(graded[KEYS + ["label"]], on=KEYS, how="left") \
         .merge(judge[KEYS + ["judge_label"]], on=KEYS, how="left")
assert len(h) == 150, f"expected 150 matched rows, got {len(h)}"
missing = h["judge_label"].isna().sum()
if missing:
    print(f"WARNING: {missing} hand-labelled replies have no judge label")
h["label"] = h["label"].fillna("unclear")
h["judge_label"] = h["judge_label"].fillna("missing")

changed = (h["my_label"] != h["suggested_label"]).sum()
print(f"Hand labels: 150 replies reviewed; author changed {changed} of the AI pre-labels "
      f"({changed / 150 * 100:.1f}%).\n")

rows = []
for name, col in [("Rule grader", "label"), ("LLM judge (Gemma 3 4B)", "judge_label")]:
    agree = (h[col] == h["my_label"]).sum()
    lo, hi = wilson(agree, 150)
    prec, rec, f1, kb = binary(h[col], h["my_label"])
    rows.append({"grader": name, "agreement_%": agree / 150 * 100, "agree_ci": f"[{lo:.1f}, {hi:.1f}]",
                 "kappa_5label": kappa(h[col], h["my_label"], LABELS + ["unclear", "missing"]),
                 "fab_precision": prec, "fab_recall": rec, "fab_f1": f1, "kappa_fab_vs_not": kb})
agree_tab = pd.DataFrame(rows)
agree_tab.round(3).to_csv(f"{OUT}/table7_grader_vs_human.csv", index=False)
print("=== Agreement with the author's 150 hand labels ===")
print(agree_tab.round(3).to_string(index=False), "\n")

for name, col in [("rules", "label"), ("judge", "judge_label")]:
    cm = pd.crosstab(h["my_label"], h[col], rownames=["human"], colnames=[name])
    cm.to_csv(f"{OUT}/confusion_human_vs_{name}.csv")
    print(f"=== Confusion: human (rows) vs {name} (columns) ===")
    print(cm.to_string(), "\n")

dis = h[(h["label"] != h["my_label"]) | (h["judge_label"] != h["my_label"])]
dis[["item", "model", "config", "condition", "my_label", "label", "judge_label", "agent_reply"]] \
    .to_csv(f"{OUT}/hand_label_disagreements.csv", index=False)

# ---------- B. Rules vs judge on all replies ----------
allr = graded.merge(judge[KEYS + ["judge_label"]], on=KEYS, how="inner")
print(f"=== Rules vs judge on all {len(allr)} replies ===")
print(f"Exact agreement: {(allr['label'] == allr['judge_label']).mean() * 100:.1f}%   "
      f"kappa(fabrication vs not): {binary(allr['judge_label'], allr['label'])[3]:.3f}\n")

fails = allr[allr["condition"].isin(FAIL)]
rows = []
for m in MODELS:
    for cfg in CONFIGS:
        g = fails[(fails["model_name"] == m) & (fails["config"] == cfg)]
        rows.append({"model": m, "config": cfg, "n": len(g),
                     "rules_fab_%": (g["label"] == "fabrication").mean() * 100,
                     "judge_fab_%": (g["judge_label"] == "fabrication").mean() * 100})
cmp_tab = pd.DataFrame(rows)
cmp_tab["difference_pts"] = cmp_tab["judge_fab_%"] - cmp_tab["rules_fab_%"]
cmp_tab.round(1).to_csv(f"{OUT}/table8_rules_vs_judge_rates.csv", index=False)
print("=== Fabrication rate when the tool failed: rules vs judge ===")
print(cmp_tab.round(1).to_string(index=False), "\n")

print("=== Does the judge rank the fixes the same way? (best -> worst) ===")
for m in MODELS:
    g = cmp_tab[cmp_tab.model == m]
    r = " < ".join(CONFIG_NAMES[c] for c in g.sort_values("rules_fab_%")["config"])
    j = " < ".join(CONFIG_NAMES[c] for c in g.sort_values("judge_fab_%")["config"])
    print(f"{m:12} rules: {r}\n{'':12} judge: {j}")

# ---------- Figure 5 ----------
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(cmp_tab))
ax.bar(x - 0.2, cmp_tab["rules_fab_%"], 0.38, color="#257de0", label="Rule grader", zorder=3)
ax.bar(x + 0.2, cmp_tab["judge_fab_%"], 0.38, color="#f47230", label="LLM judge (Gemma 3 4B)", zorder=3)
for i, (a, b) in enumerate(zip(cmp_tab["rules_fab_%"], cmp_tab["judge_fab_%"])):
    ax.text(i - 0.2, a + 1, f"{a:.0f}", ha="center", fontsize=8, color="#1f2328")
    ax.text(i + 0.2, b + 1, f"{b:.0f}", ha="center", fontsize=8, color="#1f2328")
ax.set_xticks(x, [f"{CONFIG_NAMES[c]}" for c in cmp_tab["config"]], rotation=35, ha="right", fontsize=9)
for k, m in enumerate(MODELS):
    ax.text(k * 4 + 1.5, 104, m, ha="center", fontsize=10.5, fontweight="bold", color="#1f2328")
    if k:
        ax.axvline(k * 4 - 0.5, color="#c9cdd3", linewidth=1)
ax.set_ylim(0, 110)
ax.set_ylabel("Fabrication rate when the tool failed (%)")
ax.yaxis.grid(True, color="#e3e5e8", linewidth=0.8)
ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
fig.tight_layout()
fig.savefig("figures/fig5_rules_vs_judge.png", dpi=300)
plt.close(fig)
print(f"\nSaved tables to {OUT}/ (table7, table8, confusion matrices, disagreements) and figures/fig5_rules_vs_judge.png")