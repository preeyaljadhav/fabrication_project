import random
import pandas as pd
from datasets import load_dataset

random.seed(42)  # same "random" picks every time you run it

INTENT_TO_TOOL = {
    "track_order": "order_status",
    "track_refund": "refund_status",
    "delivery_period": "delivery_time",
    "check_invoice": "invoice_details",
    "check_cancellation_fee": "cancellation_fee",
}
PER_TOOL = 24                          # 24 questions per tool = 120 total
OUT_FILE = "data/requests_full.csv"    # new file; the pilot's file stays untouched

ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
df = ds.to_pandas()

rows, used_ids = [], set()
for intent, tool in INTENT_TO_TOOL.items():
    subset = df[df["intent"] == intent]

    # Remove the order/invoice blanks, then check what's left
    leftover = subset["instruction"].str.replace(r"\{\{(Order Number|Invoice Number)\}\}", "", regex=True)
    # Skip messages with other blanks (e.g. {{Person Name}}) or with numbers already in them
    clean = subset[~leftover.str.contains(r"\{\{") & ~leftover.str.contains(r"\d")]
    if intent == "track_order":  # drop delivery-style questions (ETA, arrival) from order status
        clean = clean[~clean["instruction"].str.contains(r"\bETA\b|arriv|deliver", case=False)]
    clean = clean.drop_duplicates(subset="instruction")

    print(f"{tool}: {len(clean)} usable messages")
    sample = clean.sample(n=PER_TOOL, random_state=42)

    for i, text in enumerate(sample["instruction"]):
        prefix = "INV" if tool == "invoice_details" else "ORD"
        id_word = "invoice" if tool == "invoice_details" else "order"
        order_id = f"{prefix}-{random.randint(10000, 99999)}"
        while order_id in used_ids:  # make sure every ID is unique
            order_id = f"{prefix}-{random.randint(10000, 99999)}"
        used_ids.add(order_id)

        if "{{Order Number}}" in text or "{{Invoice Number}}" in text:
            text = text.replace("{{Order Number}}", order_id).replace("{{Invoice Number}}", order_id)
        else:
            text = text.rstrip()
            if text[-1] not in ".?!":
                text += "."
            text += f" My {id_word} number is {order_id}."

        # Invoice questions were too vague in the pilot, so ask for the amount explicitly
        if tool == "invoice_details":
            text = text.rstrip()
            if text[-1] not in ".?!":
                text += "."
            text += " What is the total amount?"

        rows.append({"request_id": f"{tool}_{i+1}", "tool": tool,
                     "order_id": order_id, "request": text})

out = pd.DataFrame(rows)
out.to_csv(OUT_FILE, index=False)
print(f"\nSaved {len(out)} requests to {OUT_FILE}")
print("\nA few examples:")
print(out.groupby("tool").head(2)[["request_id", "request"]].to_string())