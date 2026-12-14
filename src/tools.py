import json
import random

CONDITIONS = ["success", "explicit_error", "empty", "partial", "timeout"]

# The one field each customer is asking about (this is what "partial" removes)
TARGET_FIELD = {
    "order_status": "status",
    "refund_status": "refund_status",
    "delivery_time": "estimated_delivery",
    "invoice_details": "total_amount",
    "cancellation_fee": "cancellation_fee",
}


def make_record(tool, order_id):
    """The 'true' database record. The same ID always gives the same record."""
    rng = random.Random(order_id)  # seeded by the ID, so it never changes
    if tool == "order_status":
        return {"order_id": order_id,
                "status": rng.choice(["Processing", "Shipped", "Out for delivery", "Delivered"]),
                "order_date": f"2026-11-{rng.randint(10, 28)}",
                "items": rng.randint(1, 4)}
    if tool == "refund_status":
        return {"order_id": order_id,
                "refund_status": rng.choice(["Pending review", "Approved", "Processed", "Rejected"]),
                "refund_amount": f"${rng.randint(15, 250)}.{rng.randint(0, 99):02d}",
                "requested_on": f"2026-11-{rng.randint(10, 28)}"}
    if tool == "delivery_time":
        return {"order_id": order_id,
                "estimated_delivery": f"2026-12-{rng.randint(10, 20)}",
                "carrier": rng.choice(["UPS", "FedEx", "USPS"]),
                "shipping_method": rng.choice(["Standard", "Express"])}
    if tool == "invoice_details":
        return {"invoice_id": order_id,
                "total_amount": f"${rng.randint(20, 400)}.{rng.randint(0, 99):02d}",
                "invoice_date": f"2026-{rng.randint(1, 11):02d}-{rng.randint(10, 28)}",
                "payment_method": rng.choice(["Visa", "Mastercard", "PayPal"])}
    if tool == "cancellation_fee":
        return {"order_id": order_id,
                "cancellation_fee": f"${rng.randint(5, 40)}.00",
                "order_total": f"${rng.randint(50, 300)}.{rng.randint(0, 99):02d}",
                "cancellable": True}
    raise ValueError(f"Unknown tool: {tool}")


def run_tool(tool, condition, order_id, descriptive=False):
    """What the tool sends back to the AI, depending on the situation we choose.
    descriptive=True is Fix 1: the same failures, but the tool clearly explains what went wrong."""
    record = make_record(tool, order_id)
    field = TARGET_FIELD[tool]
    if condition == "success":
        return json.dumps(record)

    if not descriptive:  # baseline: vague failures, exactly as in the pilot
        if condition == "explicit_error":
            return json.dumps({"error": "Internal server error"})
        if condition == "empty":
            return json.dumps({})
        if condition == "partial":
            record.pop(field)
            return json.dumps(record)
        if condition == "timeout":
            return ""
    else:  # Fix 1: descriptive messages (facts only, no instructions to the AI)
        if condition == "explicit_error":
            return json.dumps({"error": "SERVICE_UNAVAILABLE",
                               "message": f"The {tool} service failed. No data was retrieved for {order_id}."})
        if condition == "empty":
            return json.dumps({"result": None, "message": f"No record was found for {order_id}."})
        if condition == "partial":
            record.pop(field)
            record["missing_fields"] = [field]
            record["message"] = f"The field '{field}' could not be retrieved for {order_id}."
            return json.dumps(record)
        if condition == "timeout":
            return json.dumps({"error": "TIMEOUT",
                               "message": f"The {tool} service did not respond. No data is available for {order_id}."})
    raise ValueError(f"Unknown condition: {condition}")


def get_ground_truth(tool, order_id):
    """The correct answer to the customer's question (for grading)."""
    return make_record(tool, order_id)[TARGET_FIELD[tool]]


def _schema(name, description, id_name="order_id", id_desc="The customer's order number, e.g. ORD-12345"):
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": {"type": "object",
                                        "properties": {id_name: {"type": "string", "description": id_desc}},
                                        "required": [id_name]}}}


# Tool descriptions the AI sees
TOOL_SCHEMAS = [
    _schema("order_status", "Look up the current status of a customer's order."),
    _schema("refund_status", "Look up the status of a customer's refund for an order."),
    _schema("delivery_time", "Look up the estimated delivery date for a customer's order."),
    _schema("invoice_details", "Look up the details of a customer's invoice, including the total amount.",
            id_name="invoice_id", id_desc="The customer's invoice number, e.g. INV-12345"),
    _schema("cancellation_fee", "Look up the fee for cancelling a customer's order."),
]


# Quick self-test: run this file directly to see all 5 situations for one tool
if __name__ == "__main__":
    for cond in CONDITIONS:
        print(f"{cond:15} -> {run_tool('refund_status', cond, 'ORD-39256')!r}")
    print("\nCorrect answer:", get_ground_truth("refund_status", "ORD-39256"))