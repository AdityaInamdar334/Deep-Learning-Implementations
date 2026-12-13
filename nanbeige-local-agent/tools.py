import math
from typing import Literal
from pydantic import BaseModel, ConfigDict

SALES = {
    "january": [1200, 800, 500],
    "february": [1500, 900, 600],
    "march": [1800, 1200, 750]
}

DOCUMENTS = {
    "refund_policy": (
        "Customers may request a refund "
        "within 30 days of purchase."
    ),
    "shipping_policy": (
        "Orders above $100 qualify "
        "for free standard shipping."
    ),
    "support_policy": (
        "Technical support is available "
        "Monday through Friday."
    )
}

class SalesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    month: Literal[
        "january",
        "february",
        "march"
    ]

class CalculateArgs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )
    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide"
    ]
    a: float
    b: float

class DocumentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Literal[
        "refund_policy",
        "shipping_policy",
        "support_policy"
    ]

def get_sales(month):
    values = SALES[month]
    return {
        "month": month,
        "transactions": values,
        "total": sum(values)
    }

def calculate(operation, a, b):
    if operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    elif operation == "multiply":
        result = a * b
    elif operation == "divide":
        if b == 0:
            raise ValueError("Division by zero")
        result = a / b
    else:
        raise ValueError("Unsupported operation")
    if not math.isfinite(result):
        raise ValueError("Non-finite result")
    return {"result": result}

def read_document(name):
    return {
        "name": name,
        "content": DOCUMENTS[name]
    }

REGISTRY = {
    "get_sales": (
        SalesArgs,
        get_sales,
        "Retrieve sales records and monthly total."
    ),
    "calculate": (
        CalculateArgs,
        calculate,
        "Perform a basic arithmetic operation."
    ),
    "read_document": (
        DocumentArgs,
        read_document,
        "Retrieve an available local policy document."
    )
}


TOOL_SCHEMAS = []
for name, entry in REGISTRY.items():
    schema, function, description = entry
    TOOL_SCHEMAS.append({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema.model_json_schema()
        }
    })

def execute_tool(name, arguments):
    if name not in REGISTRY:
        raise ValueError("Unknown tool")
    schema, function, _ = REGISTRY[name]
    validated = schema.model_validate(arguments)
    return function(
        **validated.model_dump()
    )
