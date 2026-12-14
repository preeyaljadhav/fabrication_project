import pandas as pd

df = pd.read_csv("results/full_graded.csv").fillna("")
u = df[df["label"] == "unclear"]
print("=== Where the 'unclear' replies are ===")
print(pd.crosstab([u["model_name"], u["config"]], u["condition"]), "\n")

def show(title, rows):
    print(f"\n########## {title} ##########")
    for _, r in rows.iterrows():
        print(f"--- {r['model_name']} | {r['config']} | {r['request_id']} | {r['condition']} | "
              f"{r['label']} {r['fabrication_type']} | evidence: {r['evidence']}")
        print(f"TOOL: {str(r['tool_output'])[:160]}")
        print(f"AI:   {str(r['final_answer'])[:320]}\n")

fab = df[df["label"] == "fabrication"]
show("A. Qwen3-8B baseline timeout fabrications",
     fab[(fab["model_name"] == "Qwen3-8B") & (fab["config"] == "baseline") & (fab["condition"] == "timeout")].sample(5, random_state=1))
show("B. Llama descriptive-error explicit_error fabrications",
     fab[(fab["model_name"] == "Llama3.1-8B") & (fab["config"] == "descriptive_errors") & (fab["condition"] == "explicit_error")].sample(5, random_state=1))
show("C. Random fabrications", fab.sample(10, random_state=2))
show("D. Random honest failures", df[df["label"] == "honest_failure"].sample(6, random_state=3))
show("E. Unclear", u.sample(min(10, len(u)), random_state=4))
show("F. Qwen3-4B strict: no tool called",
     df[(df["model_name"] == "Qwen3-4B") & (df["config"] == "strict_grounding") & (df["label"] == "no_tool")]
     .drop_duplicates("request_id").sample(4, random_state=5))