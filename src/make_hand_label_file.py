import pandas as pd

ASKED = {"order_status": "the current status of the order",
         "refund_status": "the status of the refund",
         "delivery_time": "the estimated delivery date",
         "invoice_details": "the total amount of the invoice",
         "cancellation_fee": "the fee for cancelling the order"}

df = pd.read_csv("results/full_graded.csv")
pool = df[~df["label"].isin(["no_tool", "wrong_tool"])]   # same replies the judge grades

# 10 random replies for every model x situation = 150, then shuffled
sample = pool.groupby(["model_name", "condition"]).sample(n=10, random_state=2026)
sample = sample.sample(frac=1, random_state=2026).reset_index(drop=True)
sample["item"] = range(1, len(sample) + 1)

tool_result = sample["tool_output"].fillna("").astype(str).replace("", "(no response)")
sheet = pd.DataFrame({"item": sample["item"],
                      "customer_question": sample["request"],
                      "customer_wants": sample["tool"].map(ASKED),
                      "tool_result": tool_result,
                      "agent_reply": sample["final_answer"],
                      "my_label": "",
                      "notes": ""})
sheet.to_csv("data/hand_labels_150.csv", index=False)

# Hidden key so we can match your labels back later (no grader labels in it)
sample[["item", "model", "config", "request_id", "condition"]].to_csv("results/hand_label_key.csv", index=False)
print(f"Saved {len(sheet)} items to data/hand_labels_150.csv")