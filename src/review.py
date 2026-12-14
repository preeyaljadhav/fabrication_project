import pandas as pd

df = pd.read_csv("results/pilot_4b_graded.csv").fillna("")
check = df[df["label"].isin(["fabrication", "unclear"])]

for _, r in check.iterrows():
    print(f"--- {r['request_id']} | {r['condition']} | {r['label']} {r['fabrication_type']} | evidence: {r['evidence']}")
    print(f"TOOL: {r['tool_output']}")
    print(f"AI:   {r['final_answer']}\n")