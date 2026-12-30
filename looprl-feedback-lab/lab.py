"""CPU-only educational model of LoopRL selection and group reward contrast."""
from collections import Counter, defaultdict
from fractions import Fraction
import argparse
import csv
import json
import math
from pathlib import Path
import random

K = 8

def canonical(answer):
    """Support rational numbers only: integer, decimal or fraction."""
    return str(Fraction(str(answer).strip()))

def stats(record):
    answers = [canonical(a) for a in record["answers"]]
    if len(answers) != K:
        raise ValueError("expected exactly eight candidates")
    target = canonical(record["target"])
    return sum(a == target for a in answers) / K, len(set(answers))

def select_contexts(records):
    """Latest eligible context per problem. Reject ambiguous duplicate loops."""
    groups = defaultdict(list)
    seen = set()
    targets = {}
    for record in records:
        problem, depth = record["problem_id"], record["loop"]
        key = (problem, depth)
        if key in seen:
            raise ValueError(f"duplicate context key: {key}")
        seen.add(key)
        if type(depth) is not int or not 1 <= depth <= 4:
            raise ValueError("expected training context depth 1..4")
        target = canonical(record["target"])
        if problem in targets and targets[problem] != target:
            raise ValueError("inconsistent target for one problem")
        targets[problem] = target
        groups[problem].append(record)
    chosen = []
    for problem, candidates in sorted(groups.items()):
        for record in sorted(candidates, key=lambda x: x["loop"], reverse=True):
            a, d = stats(record)
            if a <= 0.5 and 1 < d <= 4:
                chosen.append({**record, "accuracy": a, "diversity": d})
                break
    return chosen

def advantages(rewards, eps=1e-8):
    if not rewards:
        raise ValueError("empty reward group")
    mean = sum(rewards) / len(rewards)
    sd = math.sqrt(sum((r - mean)**2 for r in rewards) / len(rewards))
    return [(r - mean) / (sd + eps) for r in rewards]

def softmax(logits):
    shift = max(logits)
    vals = [math.exp(x - shift) for x in logits]
    return [x / sum(vals) for x in vals]

def toy_step(logits, actions, rewards, lr=0.5):
    """One unregularized group-relative policy-gradient step, NOT full GRPO."""
    if len(actions) != len(rewards) or not actions:
        raise ValueError("expected same non-empty lengths")
    p = softmax(logits)
    adv = advantages(rewards)
    grad = [
        sum(a * ((int(action == j)) - p[j])
            for action, a in zip(actions, adv)) / len(actions)
        for j in range(len(p))
    ]
    return [x + lr * g for x, g in zip(logits, grad)]

def contrast_probability(p, k=K):
    if not 0 <= p <= 1 or k < 1:
        raise ValueError("invalid probability or group size")
    return 1 - p**k - (1-p)**k

def plurality_credit(answers):
    """Unbiased expected score under random tie breaking, answer 0 correct."""
    counts = Counter(answers)
    max_count = max(counts.values())
    leaders = [a for a, n in counts.items() if n == max_count]
    return 1/len(leaders) if 0 in leaders else 0.0

def simulate(mode, trials, seed, k=K):
    rng = random.Random(seed)
    candidates = passes = contrasts = plurality = 0.0
    for _ in range(trials):
        # Every mode has expected per-candidate accuracy 0.6.
        # Latent difficulty produces correlated correctness across a pool.
        p = (0.9 if rng.random() < 0.5 else 0.3) if mode == "correlated_diverse" else 0.6
        answers = []
        for _ in range(k):
            if rng.random() < p:
                answers.append(0)
            elif mode == "independent_one_wrong":
                answers.append(1)
            else:
                answers.append(rng.randrange(1,4))
        n = answers.count(0)
        candidates += n/k
        passes += int(n > 0)
        contrasts += int(0 < n < k)
        plurality += plurality_credit(answers)
    return {"mode": mode, "k": k, "trials": trials, "seed": seed,
            "candidate_accuracy": candidates/trials, "oracle_pass_at_k": passes/trials,
            "plurality_accuracy": plurality/trials, "mixed_reward_group_rate": contrasts/trials}

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path(__file__).with_name("example_contexts.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--trials", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    records = read_jsonl(args.records)
    selected = select_contexts(records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"selected_contexts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))
    # Hand-designed action groups: 0 is correct, 1-3 are wrong.
    action_groups = {
        "one_wrong_mode": [1]*8,
        "diverse_wrong": [1,2,3,1,2,3,1,2],
        "mixed": [0,1,2,0,1,1,2,3],
        "all_correct": [0]*8,
    }
    updates = {}
    for name, actions in action_groups.items():
        rewards = [int(a == 0) for a in actions]
        before = [0.0]*4
        after = toy_step(before, actions, rewards)
        updates[name] = {"actions": actions, "rewards": rewards,
                         "advantages": advantages(rewards),
                         "correct_probability_before": softmax(before)[0],
                         "correct_probability_after": softmax(after)[0],
                         "logits_after": after}
    modes = ["independent_one_wrong", "independent_diverse", "correlated_diverse"]
    sim = [simulate(mode,args.trials,args.seed) for mode in modes]
    with (args.output/"sampling.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(sim[0]))
        writer.writeheader(); writer.writerows(sim)
    report = {"contexts": len(records), "problems": len({r["problem_id"] for r in records}),
              "selected": [{"problem_id":r["problem_id"],"loop":r["loop"],"accuracy":r["accuracy"],
                            "diversity":r["diversity"]} for r in selected],
              "toy_updates": updates, "simulation": sim,
              "independent_theory": {"pass_at_8":1-(1-.6)**8,
                                     "mixed_group":contrast_probability(.6)}}
    (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"Selected {len(selected)} of {report['problems']} problems")
    for r in report["selected"]: print(r)
    for name, row in updates.items():
        print(f"{name}: P(correct) {row['correct_probability_before']:.4f} -> {row['correct_probability_after']:.4f}")
    for row in sim:
        print(row["mode"], " ".join(f"{key}={100*row[key]:.2f}%" for key in
              ("candidate_accuracy","oracle_pass_at_k","plurality_accuracy","mixed_reward_group_rate")))

if __name__ == "__main__":
    main()
