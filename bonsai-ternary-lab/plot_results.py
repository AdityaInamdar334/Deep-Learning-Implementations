import json
import sys
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt

labels = []
latencies = []
success_rates = []

for filename in sys.argv[1:]:
    report = json.loads(
        Path(filename).read_text()
    )
    runs = report["runs"]
    if not runs:
        continue
    successful = [
        run for run in runs
        if run.get("correct") is True
        and run.get("finish_reason") == "stop"
    ]
    labels.append(
        report["configuration"]["label"]
    )
    if successful:
        latencies.append(
            median(
                run["elapsed_seconds"]
                for run in successful
            )
        )
    else:
        latencies.append(None)
    fully_reviewed = all(
        run.get("status") == "error"
        or run.get("finish_reason") == "length"
        or isinstance(
            run.get("correct"),
            bool
        )
        for run in runs
    )
    success_rates.append(
        100 * len(successful) / len(runs)
        if fully_reviewed else None
    )

valid_latency = [
    (label, value)
    for label, value in zip(
        labels,
        latencies
    )
    if value is not None
]

if valid_latency:
    names, values = zip(*valid_latency)
    plt.figure(figsize=(8, 5))
    plt.bar(names, values)
    plt.ylabel("Median latency (seconds)")
    plt.title(
        "Bonsai: Correct Completed Responses"
    )
    plt.tight_layout()
    plt.savefig(
        "results/latency.png",
        dpi=300
    )
    plt.close()

valid_success = [
    (label, value)
    for label, value in zip(
        labels,
        success_rates
    )
    if value is not None
]

if valid_success:
    names, values = zip(*valid_success)
    plt.figure(figsize=(8, 5))
    plt.bar(names, values)
    plt.ylim(0, 100)
    plt.ylabel("Task success (%)")
    plt.title("Bonsai: Task Reliability")
    plt.tight_layout()
    plt.savefig(
        "results/task_success.png",
        dpi=300
    )
    plt.close()
