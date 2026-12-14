from datasets import load_dataset

df = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train").to_pandas()

print("Columns:", list(df.columns))
print("Total rows:", len(df))
print("\nMessages per intent:")
print(df["intent"].value_counts())
print("\nExample messages:")
print(df[["intent", "instruction"]].sample(5, random_state=1).to_string())