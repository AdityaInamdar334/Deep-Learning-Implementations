import argparse
import json
import math
from pathlib import Path
from statistics import median
from agent import run_agent

TASKS = [
    {
        "name": "january_total",
        "question": (
            "What was January's total revenue? "
            "Use the sales tool."
        ),
        "expected": 2500,
        "required_months": ["january"]
    },
    {
        "name": "combined_revenue",
        "question": (
            "What was the combined revenue "
            "for January and February? "
            "Retrieve both months."
        ),
        "expected": 5500,
        "required_months": [
            "january",
            "february"
        ]
    },
    {
        "name": "growth_percentage",
        "question": (
            "By what percentage did revenue "
            "increase from January to March? "
            "Retrieve both months."
        ),
        "expected": 50,
        "required_months": [
            "january",
            "march"
        ]
    },
    {
        "name": "quarter_total",
        "question": (
            "Calculate total revenue across "
            "January, February and March. "
            "Retrieve all three months."
        ),
        "expected": 9250,
        "required_months": [
            "january",
            "february",
            "march"
        ]
    },
    {
        "name": "refund_period",
        "question": (
            "Retrieve the refund policy. "
            "How many days does a customer "
            "have to request a refund? "
            "Return a numeric answer."
        ),
        "expected": 30,
        "required_document": "refund_policy"
    }
]


def evaluate(result, task):
    if result["status"] != "completed":
        return False, False
    try:
        parsed = json.loads(result["answer"])
        if not isinstance(parsed, dict):
            return False, False
        if set(parsed) != {"answer"}:
            return False, False
        value = parsed["answer"]
        if type(value) not in (int, float):
            return False, False
        correct = math.isclose(
            value,
            task["expected"],
            rel_tol=1e-6,
            abs_tol=1e-6
        )
    except (ValueError, TypeError, KeyError):
        return False, False
    months = set()
    documents = set()
    for call in result["trace"]:
        if not call["success"]:
            continue
        args = json.loads(
            call["arguments"]
        )
        if call["tool"] == "get_sales":
            months.add(args["month"])
        if call["tool"] == "read_document":
            documents.add(args["name"])
    required_months = set(
        task.get("required_months", [])
    )
    grounded = required_months.issubset(
        months
    )
    required_document = task.get(
        "required_document"
    )
    if required_document is not None:
        grounded = (
            grounded
            and required_document in documents
        )
    return correct, grounded


parser = argparse.ArgumentParser()
parser.add_argument(
    "--label",
    required=True
)
parser.add_argument(
    "--hardware",
    required=True
)
parser.add_argument(
    "--quant",
    required=True
)
parser.add_argument(
    "--thinking",
    choices=["default", "on", "off"],
    default="default"
)
parser.add_argument(
    "--repeats",
    type=int,
    default=3
)
parser.add_argument(
    "--budget",
    type=int,
    default=1024
)
args = parser.parse_args()
thinking = {
    "default": None,
    "on": True,
    "off": False
}[args.thinking]
directory = Path("results")
directory.mkdir(exist_ok=True)
report = {
    "configuration": vars(args),
    "runs": []
}
for repeat in range(args.repeats):
    for task in TASKS:
        print(
            f"Task: {task['name']}, "
            f"trial: {repeat + 1}"
        )
        try:
            result = run_agent(
                task["question"],
                thinking=thinking,
                budget=args.budget
            )
            correct, grounded = evaluate(
                result,
                task
            )
        except Exception as exc:
            result = {
                "status": "error",
                "error": str(exc)
            }
            correct = False
            grounded = False
        result["task"] = task["name"]
        result["repeat"] = repeat
        result["correct"] = correct
        result["grounded"] = grounded
        result["success"] = (
            correct and grounded
        )
        report["runs"].append(result)
        path = (
            directory / f"{args.label}.json"
        )
        path.write_text(
            json.dumps(report, indent=2)
        )

runs = report["runs"]
successes = [
    run for run in runs
    if run["success"]
]
latencies = [
    run["elapsed_seconds"]
    for run in successes
    if "elapsed_seconds" in run
]
print("\nAttempts:", len(runs))
print("Successful:", len(successes))
if runs:
    print(
        "Success rate:",
        len(successes) / len(runs)
    )
if latencies:
    print(
        "Median successful latency:",
        median(latencies)
    )
