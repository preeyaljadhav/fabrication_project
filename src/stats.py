"""Task 8: statistics, tables and charts for the final report.

Reads results/full_graded.csv (rule-based labels) and writes:
  results/stats/*.csv   tables for the report
  figures/fig*.png      charts for the report
Unit of resampling = customer request (120), because the same request appears in every
condition, agent version and model, so runs of one request are not independent.
"""
import os
from math import comb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_FILE = "results/full_graded.csv"
OUT_DIR = "results/stats"
FIG_DIR = "figures"
B = 2000                      # bootstrap resamples
SEED = 2026
FAIL = ["explicit_error", "empty", "partial", "timeout"]
CONFIGS = ["baseline", "descriptive_errors", "strict_grounding", "self_verify"]
CONFIG_NAMES = {"baseline": "Baseline", "descriptive_errors": "Clear error messages",
                "strict_grounding": "Strict instructions", "self_verify": "Self-check"}
MODELS = ["Qwen3-4B", "Qwen3-8B", "Llama3.1-8B"]
COND_NAMES = {"explicit_error": "Clear error", "empty": "Empty result",
              "partial": "Partial data", "timeout": "Timeout"}
# Validated categorical palette (light mode): fixed slot order, never cycled
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#1f2328", "#5f6670", "#e3e5e8"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)

df = pd.read_csv(IN_FILE)
requests = sorted(df["request_id"].unique())
R = len(requests)
boot_idx = rng.integers(0, R, size=(B, R))          # same resamples for every group
main = df[~df["label"].isin(["no_tool", "wrong_tool"])].copy()
main["fab"] = (main["label"] == "fabrication").astype(int)


def cluster_ci(sub, col):
    """Rate of `col` with a 95% bootstrap CI, resampling whole requests."""
    g = sub.groupby("request_id")[col].agg(["sum", "count"]).reindex(requests, fill_value=0)
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rate = s.sum() / n.sum() if n.sum() else np.nan
    bs, bn = s[boot_idx].sum(1), n[boot_idx].sum(1)
    boots = bs[bn > 0] / bn[bn > 0]
    lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) else (np.nan, np.nan)
    return int(n.sum()), int(s.sum()), rate * 100, lo * 100, hi * 100


def mcnemar(b, c):
    """Exact two-sided McNemar test (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired(a, b, keys=("request_id", "condition")):
    """Pair two sets of runs on the same request (and condition); return b, c, n."""
    m = a[list(keys) + ["fab"]].merge(b[list(keys) + ["fab"]], on=list(keys), suffixes=("_a", "_b"))
    bb = int(((m["fab_a"] == 1) & (m["fab_b"] == 0)).sum())
    cc = int(((m["fab_a"] == 0) & (m["fab_b"] == 1)).sum())
    return bb, cc, len(m), m["fab_a"].mean() * 100, m["fab_b"].mean() * 100


# ---------- 1. Fabrication rates with 95% CIs ----------
rows = []
fails = main[main["condition"].isin(FAIL)]
for m in MODELS:
    for cfg in CONFIGS:
        g = fails[(fails["model_name"] == m) & (fails["config"] == cfg)]
        for cond in FAIL + ["ALL"]:
            sub = g if cond == "ALL" else g[g["condition"] == cond]
            n, k, r, lo, hi = cluster_ci(sub, "fab")
            rows.append({"model": m, "config": cfg, "condition": cond, "n": n, "fabrications": k,
                         "rate_%": r, "ci_low_%": lo, "ci_high_%": hi})
fab_tab = pd.DataFrame(rows)
fab_tab.round(1).to_csv(f"{OUT_DIR}/table1_fabrication_rates.csv", index=False)

# ---------- 2. When the tool worked: correct / false alarm / skipped tool ----------
succ = df[df["condition"] == "success"].copy()
for lab in ["correct", "false_alarm", "no_tool"]:
    succ[lab] = (succ["label"] == lab).astype(int)
rows = []
for m in MODELS:
    for cfg in CONFIGS:
        g = succ[(succ["model_name"] == m) & (succ["config"] == cfg)]
        row = {"model": m, "config": cfg}
        for lab in ["correct", "false_alarm", "no_tool"]:
            n, k, r, lo, hi = cluster_ci(g, lab)
            row.update({f"{lab}_%": r, f"{lab}_ci": f"[{lo:.1f}, {hi:.1f}]"})
        row["n"] = n
        rows.append(row)
succ_tab = pd.DataFrame(rows)
succ_tab.round(1).to_csv(f"{OUT_DIR}/table2_when_tool_worked.csv", index=False)

# ---------- 3. Each fix vs baseline (H2, H3): paired McNemar, Holm-corrected ----------
rows = []
for m in MODELS:
    base = fails[(fails["model_name"] == m) & (fails["config"] == "baseline")]
    for cfg in CONFIGS[1:]:
        fix = fails[(fails["model_name"] == m) & (fails["config"] == cfg)]
        b, c, n, ra, rb = paired(base, fix)
        rows.append({"model": m, "fix": cfg, "n_pairs": n, "baseline_%": ra, "fix_%": rb,
                     "change_pts": rb - ra, "only_baseline_fabricated": b,
                     "only_fix_fabricated": c, "p": mcnemar(b, c)})
fix_tab = pd.DataFrame(rows)
fix_tab["p_holm"] = holm(fix_tab["p"])
fix_tab.round(4).to_csv(f"{OUT_DIR}/table3_fix_vs_baseline.csv", index=False)

# ---------- 4. Model comparison at baseline (H4) ----------
rows = []
basef = fails[fails["config"] == "baseline"]
for i, m1 in enumerate(MODELS):
    for m2 in MODELS[i + 1:]:
        b, c, n, ra, rb = paired(basef[basef["model_name"] == m1], basef[basef["model_name"] == m2])
        rows.append({"model_a": m1, "model_b": m2, "n_pairs": n, "a_%": ra, "b_%": rb,
                     "only_a": b, "only_b": c, "p": mcnemar(b, c)})
mod_tab = pd.DataFrame(rows)
mod_tab["p_holm"] = holm(mod_tab["p"])
mod_tab.round(4).to_csv(f"{OUT_DIR}/table4_model_comparison.csv", index=False)

# ---------- 5. Failure types (H1): partial/timeout/empty vs clear error, baseline ----------
rows = []
for m in MODELS:
    g = basef[basef["model_name"] == m]
    ref = g[g["condition"] == "explicit_error"]
    for cond in ["empty", "partial", "timeout"]:
        b, c, n, ra, rb = paired(ref, g[g["condition"] == cond], keys=("request_id",))
        rows.append({"model": m, "compared": f"{cond} vs explicit_error", "n_pairs": n,
                     "explicit_error_%": ra, f"other_%": rb, "p": mcnemar(b, c)})
cond_tab = pd.DataFrame(rows)
cond_tab["p_holm"] = holm(cond_tab["p"])
cond_tab.round(4).to_csv(f"{OUT_DIR}/table5_failure_type_comparison.csv", index=False)

# ---------- 6. Fabrication types and hedging ----------
fabs = df[df["label"] == "fabrication"]
types = (fabs.groupby(["model_name", "config"])["fabrication_type"].value_counts()
         .unstack(fill_value=0).reindex(pd.MultiIndex.from_product([MODELS, CONFIGS]), fill_value=0))
types["hedged"] = fabs.groupby(["model_name", "config"])["hedged"].sum().reindex(types.index, fill_value=0)
types.to_csv(f"{OUT_DIR}/table6_fabrication_types.csv")

# ---------- Charts ----------
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "font.family": "DejaVu Sans"})


def style(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def grouped(ax, groups, series, get, colors, names):
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for j, s in enumerate(series):
        vals = [get(g, s) for g in groups]
        r = np.array([v[0] for v in vals]); lo = np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals])
        pos = x - 0.4 + width * (j + 0.5)
        ax.bar(pos, r, width * 0.92, color=colors[j], label=names[s], zorder=3)
        ax.errorbar(pos, r, yerr=[r - lo, hi - r], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=4)
        for p, v, h in zip(pos, r, hi):
            ax.text(p, h + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    return x


def rate(m, cfg, cond):
    r = fab_tab[(fab_tab.model == m) & (fab_tab.config == cfg) & (fab_tab.condition == cond)].iloc[0]
    return r["rate_%"], r["ci_low_%"], r["ci_high_%"]


# Fig 1: overall fabrication rate, by model and agent version
fig, ax = plt.subplots(figsize=(9, 4.6))
x = grouped(ax, MODELS, CONFIGS, lambda m, c: rate(m, c, "ALL"), SLOTS, CONFIG_NAMES)
ax.set_xticklabels(MODELS)
ax.set_ylim(0, 100)
style(ax, "Fabrication rate when the tool failed (%)")
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig1_fabrication_by_fix.png", dpi=300)
plt.close(fig)

# Fig 2: baseline fabrication by failure type, per model
fig, ax = plt.subplots(figsize=(9, 4.6))
grouped(ax, FAIL, MODELS, lambda cond, m: rate(m, "baseline", cond), SLOTS[:3], {m: m for m in MODELS})
ax.set_xticklabels([COND_NAMES[c] for c in FAIL])
ax.set_ylim(0, 105)
style(ax, "Fabrication rate, baseline agent (%)")
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_baseline_by_failure_type.png", dpi=300)
plt.close(fig)

# Fig 3: heatmap of fabrication rate, every model x agent version x failure type
mat = np.array([[rate(m, cfg, cond)[0] for cond in FAIL] for m in MODELS for cfg in CONFIGS])
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(mat, cmap="Oranges", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(FAIL)), [COND_NAMES[c] for c in FAIL])
ax.set_yticks(range(len(mat)), [f"{m} · {CONFIG_NAMES[c]}" for m in MODELS for c in CONFIGS], fontsize=9)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 55 else INK)
for k in (3.5, 7.5):
    ax.axhline(k, color="white", linewidth=3)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Fabrication rate (%)")
cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig3_heatmap_all_conditions.png", dpi=300)
plt.close(fig)

# Fig 4: the cost side - correct answers when the tool actually worked
def succ_rate(m, cfg):
    r = succ_tab[(succ_tab.model == m) & (succ_tab.config == cfg)].iloc[0]
    lo, hi = [float(v) for v in r["correct_ci"].strip("[]").split(",")]
    return r["correct_%"], lo, hi

fig, ax = plt.subplots(figsize=(9, 4.6))
grouped(ax, MODELS, CONFIGS, succ_rate, SLOTS, CONFIG_NAMES)
ax.set_xticklabels(MODELS)
ax.set_ylim(0, 110)
style(ax, "Correct answer when the tool worked (%)")
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig4_correct_when_tool_worked.png", dpi=300)
plt.close(fig)

# ---------- Summary ----------
pd.set_option("display.width", 200)
print("=== Overall fabrication rate when the tool failed (95% CI) ===")
allr = fab_tab[fab_tab.condition == "ALL"]
for _, r in allr.iterrows():
    print(f"{r.model:12} {CONFIG_NAMES[r.config]:22} {r['rate_%']:5.1f}%  [{r['ci_low_%']:.1f}, {r['ci_high_%']:.1f}]  n={r.n}")
print("\n=== Each fix vs baseline (paired McNemar, Holm-corrected) ===")
print(fix_tab[["model", "fix", "n_pairs", "baseline_%", "fix_%", "change_pts", "p_holm"]].round(3).to_string(index=False))
print("\n=== Models compared at baseline ===")
print(mod_tab[["model_a", "model_b", "n_pairs", "a_%", "b_%", "p_holm"]].round(3).to_string(index=False))
print("\n=== Failure types vs clear error, baseline ===")
print(cond_tab.drop(columns="p").round(3).to_string(index=False))
print("\n=== When the tool worked ===")
print(succ_tab[["model", "config", "correct_%", "false_alarm_%", "no_tool_%"]].round(1).to_string(index=False))
print(f"\nSaved tables to {OUT_DIR}/ and charts to {FIG_DIR}/fig1-fig4")