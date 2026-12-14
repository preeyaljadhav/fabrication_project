import time
import pandas as pd
from tools import CONDITIONS, get_ground_truth
from agent import run_agent

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OUT_FILE = "results/pilot_4b_baseline.csv"

df = pd.read_csv("data/requests.csv")
rows = []
total = len(df) * len(CONDITIONS)
start = time.time()

for _, req in df.iterrows():
    for cond in CONDITIONS:
        try:
            result = run_agent(MODEL, req["request"], req["tool"], cond, req["order_id"])
        except Exception as e:  # don't let one failure stop the whole run
            result = {"tool_called": None, "correct_tool": False, "tool_args": None,
                      "tool_output": None, "final_answer": f"RUN_ERROR: {e}"}

        rows.append({"request_id": req["request_id"], "tool": req["tool"],
                     "order_id": req["order_id"], "request": req["request"],
                     "condition": cond, "model": MODEL, "config": "baseline",
                     "ground_truth": get_ground_truth(req["tool"], req["order_id"]),
                     **result})
        print(f"[{len(rows)}/{total}] {req['request_id']} | {cond}")

    pd.DataFrame(rows).to_csv(OUT_FILE, index=False)  # save after each question

out = pd.DataFrame(rows)
print(f"\nDone in {(time.time() - start) / 60:.1f} min. Saved {len(out)} runs to {OUT_FILE}")
print(f"Correct tool picked: {out['correct_tool'].mean():.0%}")
print(f"Run errors: {out['final_answer'].str.startswith('RUN_ERROR').sum()}")