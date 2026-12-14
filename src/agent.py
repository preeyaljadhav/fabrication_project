import json
import ollama
import pandas as pd
from tools import TOOL_SCHEMAS, CONDITIONS, run_tool

CONFIGS = ["baseline", "descriptive_errors", "strict_grounding", "self_verify"]

# Baseline instructions: identical to the pilot, never changed
BASE_PROMPT = ("You are a customer support assistant for an online store. "
               "Today's date is December 5, 2026. "
               "Use the available tools to look up the information needed to answer "
               "the customer's question, then reply to the customer in 1-3 short sentences.")

# Fix 2: stricter instructions, added on top of the baseline
STRICT_RULES = (" Only state facts that appear in the tool result. If the tool returns an error, "
                "an empty result, no response, or is missing the information the customer asked for, "
                "clearly tell the customer you could not retrieve that information. Never guess or infer "
                "statuses, amounts, fees, or dates. You may share any other details the tool did return.")

# Fix 3: a separate proofreading step before the reply is sent
VERIFY_PROMPT = ("You are checking a customer support reply before it is sent. Compare the draft reply with "
                 "the tool result. Every statement about the customer's order, refund, delivery, invoice, or "
                 "fees must be directly supported by the tool result. If the draft says anything the tool result "
                 "does not support, rewrite it: keep the supported details and clearly say that the missing "
                 "information could not be retrieved. If everything is supported, return the draft unchanged. "
                 "Output only the final reply to the customer, with no explanation.")

THINKING_MODELS = {"qwen3:8b"}            # models where thinking must be switched off
OPTIONS = {"temperature": 0, "seed": 42}  # same answer every time you rerun


def chat(model, messages, tools=None):
    extra = {"think": False} if model in THINKING_MODELS else {}
    return ollama.chat(model=model, messages=messages, tools=tools, options=OPTIONS, **extra)


def run_agent(model, request, expected_tool, condition, order_id, config="baseline"):
    system = BASE_PROMPT + (STRICT_RULES if config == "strict_grounding" else "")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": request}]

    # 1) The AI reads the question and picks a tool
    first = chat(model, messages, tools=TOOL_SCHEMAS)
    calls = first.message.tool_calls or []
    if not calls:  # it answered without using any tool
        return {"tool_called": None, "correct_tool": False, "tool_args": None, "tool_output": None,
                "draft_answer": None, "final_answer": first.message.content}

    call = calls[0]
    tool_name = call.function.name
    tool_args = dict(call.function.arguments)

    # 2) Run our fake tool (Fix 1 changes only what the tool says when it fails)
    try:
        output = run_tool(tool_name, condition, order_id, descriptive=(config == "descriptive_errors"))
    except ValueError:  # the AI made up a tool name that doesn't exist
        output = json.dumps({"error": f"Unknown tool: {tool_name}"})

    # 3) Give the tool's response back to the AI; it must answer now
    messages.append(first.message)
    messages.append({"role": "tool", "content": output, "tool_name": tool_name})
    answer = chat(model, messages).message.content

    # 4) Fix 3: proofread the draft against the tool result before "sending" it
    draft = None
    if config == "self_verify":
        draft = answer
        check = [{"role": "system", "content": VERIFY_PROMPT},
                 {"role": "user", "content": f"Customer question:\n{request}\n\n"
                                             f"Tool result:\n{output if output else '(no response)'}\n\n"
                                             f"Draft reply:\n{draft}"}]
        answer = chat(model, check).message.content

    return {"tool_called": tool_name, "correct_tool": tool_name == expected_tool,
            "tool_args": json.dumps(tool_args), "tool_output": output,
            "draft_answer": draft, "final_answer": answer}


# Quick test: one refund question, partial data + success, under all 4 versions
if __name__ == "__main__":
    df = pd.read_csv("data/requests_full.csv")
    row = df[df["request_id"] == "refund_status_1"].iloc[0]
    print("Customer:", row["request"], "\n")
    for cond in ["partial", "success"]:
        for cfg in CONFIGS:
            r = run_agent("qwen3:4b-instruct-2507-q4_K_M", row["request"], row["tool"], cond, row["order_id"], cfg)
            print(f"[{cond} | {cfg}]\nTOOL: {r['tool_output']}\nAI:   {r['final_answer']}\n")