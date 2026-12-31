"""A CPU-only toy state-machine illustration, NOT the InvariKV implementation."""
import argparse
import copy
import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
import platform

INTERVAL = 8
KEEP = 6
VOCAB = 97

def digest(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()

@dataclass
class Cache:
    entries: list = field(default_factory=list)  # [position, token, votes]
    position: int = 0

    def fingerprint(self):
        return digest(self.position, self.entries)

    def vote(self, token, position):
        for e in self.entries:
            # A tiny integer scoring function, deterministic given committed tokens.
            e[2] += int((3 * e[1] + token + position) % 7 < 3)

    def commit(self, token):
        self.position += 1
        self.vote(token, self.position)
        self.entries.append([self.position, token, 0])

    def refresh(self):
        # Stable tie-breaking by absolute position. Preserve sequence order.
        chosen = sorted(self.entries, key=lambda e: (e[2], e[0]), reverse=True)[:KEEP]
        self.entries = sorted(chosen, key=lambda e: e[0])

def sample(cache, seed, request):
    # Hash an integer cache state and keyed random input. This stands in for a
    # deterministic logit/sampling function; it is not a trained model.
    p = cache.position + 1
    return int(digest(cache.fingerprint(), seed, request, p)[:16], 16) % VOCAB

def generate(seed, schedule, mode, n=96, request="request-A"):
    cache = Cache()
    tokens = []
    trace = []
    k = 0
    while len(tokens) < n:
        step = min(schedule[k % len(schedule)], n-len(tokens))
        k += 1
        if mode == "invariant":
            # Don't read past a refresh boundary before it is applied.
            step = min(step, INTERVAL - cache.position % INTERVAL)
        start = cache.position
        for _ in range(step):
            t = sample(cache, seed, request)
            cache.commit(t)
            tokens.append(t)
            if mode == "invariant" and cache.position % INTERVAL == 0:
                cache.refresh()
            trace.append(cache.fingerprint())
        if mode == "delayed" and start // INTERVAL != cache.position // INTERVAL:
            # Deliberately buggy: transitions due inside a step occur only at
            # the end of it. Later positions saw an obsolete cache.
            cache.refresh()
            trace[-1] = cache.fingerprint()
    return tokens, cache, trace

def first_difference(a, b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x != y), None)

def rollback_demo():
    """Compare speculative vote pollution with a commit-only transaction."""
    _, base, _ = generate(42, [1], "invariant", 16)
    # Force one rejected draft. Rather than committing, a buggy path records
    # its votes on the live cache, then commits the true correction.
    target = sample(base, 42, "request-A")
    rejected = (target + 1) % VOCAB
    clean = copy.deepcopy(base)
    clean.commit(target)
    buggy = copy.deepcopy(base)
    buggy.vote(rejected, buggy.position + 1)
    buggy.commit(target)
    # Correct implementation votes on a private speculative copy and drops it.
    speculative = copy.deepcopy(base)
    speculative.vote(rejected, speculative.position+1)
    restored = copy.deepcopy(base)
    restored.commit(target)
    return {
        "committed_token": target,
        "rejected_draft": rejected,
        "clean_state_hash": clean.fingerprint(),
        "commit_only_state_hash": restored.fingerprint(),
        "leaked_vote_state_hash": buggy.fingerprint(),
        "commit_only_matches": clean.fingerprint() == restored.fingerprint(),
        "leaked_vote_matches": clean.fingerprint() == buggy.fingerprint(),
        "clean_next_token": sample(clean, 42, "request-A"),
        "leaked_vote_next_token": sample(buggy, 42, "request-A"),
    }

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    schedules = {"single": [1], "three": [3], "four": [4], "seven": [7],
                 "mixed": [2,7,1,5,3]}
    rows = []
    for seed in range(64):
        ref, rc, rt = generate(seed, [1], "invariant")
        for mode in ("delayed","invariant"):
            for name,schedule in schedules.items():
                actual,cache,trace=generate(seed,schedule,mode)
                rows.append({"seed": seed, "mode": mode,"schedule":name,
                             "same_tokens":actual==ref,
                             "same_final_cache":cache.fingerprint()==rc.fingerprint(),
                             "same_all_states":trace==rt,
                             "first_token_difference":first_difference(ref,actual),
                             "first_state_difference":first_difference(rt,trace),
                             "token_sha256":digest(actual)})
    with (out/"comparisons.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for mode in ("delayed","invariant"):
        for name in schedules:
            batch=[r for r in rows if r["mode"]==mode and r["schedule"]==name]
            diffs=[r["first_token_difference"] for r in batch if r["first_token_difference"] is not None]
            summary.append({"mode":mode,"schedule":name,"comparisons":len(batch),
                            "identical_tokens":sum(r["same_tokens"] for r in batch),
                            "identical_all_states":sum(r["same_all_states"] for r in batch),
                            "min_first_difference":min(diffs) if diffs else None})
    result={"summary":summary,"rollback":rollback_demo(),
            "config":{"seeds":64,"tokens":96,"refresh_interval":INTERVAL,"keep_at_refresh":KEEP,
                      "python":platform.python_version(),"platform":platform.platform()}}
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for row in summary:print(row)
    print(result["rollback"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results")
    main(Path(p.parse_args().out))
