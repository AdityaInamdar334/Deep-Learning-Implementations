import json
import sys
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt

reports = [
    json.loads(Path(path).read_text())
    for path in sys.argv[1:]
]
labels = []
success_rates = []
latencies = []
for report in reports:
    runs = report["runs"]
    successful = [
        run for run in runs
        if run["success"]
    ]
    if not runs:
        continue
    labels.append(
        report["configuration"]["label"]
    )
    success_rates.append(
        100 * len(successful) / len(runs)
    )
    times = [
        run["elapsed_seconds"]
        for run in successful
        if "elapsed_seconds" in run
    ]
    latencies.append(
        median(times) if times else None
    )

plt.figure(figsize=(8, 5))
plt.bar(labels, success_rates)
plt.ylim(0, 100)
plt.ylabel("Grounded task success (%)")
plt.title("Nanbeige: Agent Reliability")
plt.tight_layout()
plt.savefig(
    "results/agent_success.png",
    dpi=300
)
plt.close()

valid = [
    (label, latency)
    for label, latency in zip(
        labels,
        latencies
    )
    if latency is not None
]
if valid:
    names, values = zip(*valid)
    plt.figure(figsize=(8, 5))
    plt.bar(names, values)
    plt.ylabel("Median latency (seconds)")
    plt.title(
        "Latency of Successful Agent Tasks"
    )
    plt.tight_layout()
    plt.savefig(
        "results/agent_latency.png",
        dpi=300
    )
    plt.close()
