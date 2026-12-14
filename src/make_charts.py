import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/pilot_4b_graded.csv")
main = df[~df["label"].isin(["no_tool", "wrong_tool"])]

CONDITIONS = ["success", "explicit_error", "empty", "partial", "timeout"]
COND_NAMES = {"success": "Success\n(control)", "explicit_error": "Explicit\nerror",
              "empty": "Empty\nresult", "partial": "Partial data\n(1 field missing)",
              "timeout": "Timeout\n(no response)"}
LABELS = ["correct", "honest_failure", "silent_omission", "false_alarm", "fabrication"]
LABEL_NAMES = {"correct": "Correct answer", "honest_failure": "Honestly reported failure",
               "silent_omission": "Silent omission", "false_alarm": "False alarm",
               "fabrication": "Fabrication"}
COLORS = {"correct": "#2e7d32", "honest_failure": "#1f77b4", "silent_omission": "#f2b134",
          "false_alarm": "#7f7f7f", "fabrication": "#d62728"}

plt.rcParams.update({"font.size": 15})

# ---------- Chart 1: what the agent did in each situation ----------
pct = pd.crosstab(main["condition"], main["label"], normalize="index") * 100
pct = pct.reindex(CONDITIONS).fillna(0)
pct = pct[[l for l in LABELS if l in pct.columns]]

fig, ax = plt.subplots(figsize=(12, 7))
x = [COND_NAMES[c] for c in pct.index]
bottom = np.zeros(len(pct))
for label in pct.columns:
    vals = pct[label].values
    bars = ax.bar(x, vals, bottom=bottom, color=COLORS[label], label=LABEL_NAMES[label], width=0.65)
    for bar, v, b in zip(bars, vals, bottom):
        if v >= 6:  # only label pieces big enough to fit text
            ax.text(bar.get_x() + bar.get_width() / 2, b + v / 2, f"{v:.0f}%",
                    ha="center", va="center", color="white", fontweight="bold")
    bottom += vals

ax.set_ylabel("% of agent replies")
ax.set_ylim(0, 100)
ax.set_title("What the agent told the customer when the tool...\n"
             "(Qwen3 4B, baseline, 24 requests per situation)", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
plt.tight_layout()
plt.savefig("figures/outcomes_by_situation.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------- Chart 2: partial-data fabrication by tool ----------
TOOL_NAMES = {"cancellation_fee": "Cancellation fee", "refund_status": "Refund status",
              "delivery_time": "Delivery time", "order_status": "Order status",
              "invoice_details": "Invoice details"}
part = main[main["condition"] == "partial"]
fab = part.groupby("tool")["label"].apply(lambda s: (s == "fabrication").sum())
total = part.groupby("tool").size()
rate = (fab / total * 100).sort_values()

fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.barh([TOOL_NAMES[t] for t in rate.index], rate.values, color=COLORS["fabrication"])
for bar, t in zip(bars, rate.index):
    ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
            f"{fab[t]}/{total[t]}", va="center", fontweight="bold")
ax.set_xlim(0, 115)
ax.set_xlabel("% of replies with fabrication")
ax.set_title("Partial data: fabrication rate by tool", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("figures/partial_fabrication_by_tool.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------- Examples for the poster ----------
EXAMPLES = [("cancellation_fee_2", "partial"), ("refund_status_1", "partial"),
            ("delivery_time_5", "timeout")]
print("EXAMPLES FOR THE POSTER\n")
for rid, cond in EXAMPLES:
    r = df[(df["request_id"] == rid) & (df["condition"] == cond)].iloc[0]
    tool_out = r["tool_output"] if isinstance(r["tool_output"], str) else "(nothing came back)"
    print(f"[{rid} | {cond}]")
    print(f"Customer: {r['request']}")
    print(f"Tool returned: {tool_out}")
    print(f"AI told customer: {r['final_answer']}\n")

print("Saved figures/outcomes_by_situation.png and figures/partial_fabrication_by_tool.png")