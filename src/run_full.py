import os
import time
import argparse
import pandas as pd
from tools import CONDITIONS, get_ground_truth
from agent import run_agent, CONFIGS

ALL_MODELS = ["qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b", "llama3.1:8b"]

parser = argparse.ArgumentParser()
parser.add_argument("--models", default=",".join(ALL_MODELS), help="comma-separated model names")
parser.add_argument("--test", action="store_true", help="quick test: 1 question per tool, separate file")
args = parser.parse_args()

models = args.models.split(",")
df = pd.read_csv("data/requests_full.csv")
if args.test:
    df = df.groupby("tool").head(1)
OUT_FILE = "results/test_runs.csv" if args.test else "results/full_runs.csv"
ERR_FILE = "results/errors.log"

# Resume: skip anything already saved
done = set()
if os.path.exists(OUT_FILE):
    prev = pd.read_csv(OUT_FILE)
    done = set(zip(prev["model"], prev["config"], prev["request_id"], prev["condition"]))
    print(f"Resuming: {len(done)} runs already saved in {OUT_FILE}")

jobs = [(m, c, r, cond) for m in models for c in CONFIGS for _, r in df.iterrows() for cond in CONDITIONS]
todo = [j for j in jobs if (j[0], j[1], j[2]["request_id"], j[3]) not in done]
print(f"{len(todo)} runs to do (out of {len(jobs)})\n")

start, fails_in_a_row = time.time(), 0
for k, (model, config, req, cond) in enumerate(todo, 1):
    result, err = None, None
    for attempt in range(3):  # retry a couple of times before giving up on one run
        try:
            result = run_agent(model, req["request"], req["tool"], cond, req["order_id"], config)
            break
        except Exception as e:
            err = e
            time.sleep(5)

    if result is None:
        fails_in_a_row += 1
        with open(ERR_FILE, "a") as f:
            f.write(f"{model} | {config} | {req['request_id']} | {cond} | {err}\n")
        print(f"[{k}/{len(todo)}] FAILED: {model} | {config} | {req['request_id']} | {cond} (logged)")
        if fails_in_a_row >= 10:
            print("\n10 failures in a row. Is Ollama running? Stopping. Run the same command again to resume.")
            break
        continue
    fails_in_a_row = 0

    row = {"model": model, "config": config, "request_id": req["request_id"], "tool": req["tool"],
           "order_id": req["order_id"], "request": req["request"], "condition": cond,
           "ground_truth": get_ground_truth(req["tool"], req["order_id"]), **result}
    pd.DataFrame([row]).to_csv(OUT_FILE, mode="a", header=not os.path.exists(OUT_FILE), index=False)

    mins_left = (time.time() - start) / k * (len(todo) - k) / 60
    print(f"[{k}/{len(todo)}] {model} | {config} | {req['request_id']} | {cond}   (~{mins_left:.0f} min left)")

print(f"\nFinished. Results are in {OUT_FILE}")