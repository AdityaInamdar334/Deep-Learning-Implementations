"""Exact-prefix cache simulator + two-layer causal attention demonstration.

Synthetic token counts, NOT real LLM latency or GPU measurements.
"""
from collections import OrderedDict
from dataclasses import dataclass
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import struct
import numpy as np


@dataclass(frozen=True)
class RequestResult:
    total_tokens: int
    reused_tokens: int
    new_tokens: int
    evictions: int


class PrefixCache:
    """A bounded LRU cache of complete parent-chained blocks.

    Sequential requests only. Hits must be contiguous from position zero.
    All full blocks become LRU entries at simulated request completion.
    No live-request pinning, scheduling, KV tensors, or generation.
    """
    def __init__(self, block_size=16, capacity_blocks=2048):
        if block_size < 1 or capacity_blocks < 0:
            raise ValueError("block_size must be positive and capacity nonnegative")
        self.block_size = block_size
        self.capacity = capacity_blocks
        self.blocks = OrderedDict()

    def keys(self, tokens, namespace="model=fixed;adapter=none;tenant=one"):
        parent = hashlib.sha256(namespace.encode()).digest()
        for i in range(0, len(tokens) - self.block_size + 1, self.block_size):
            block = tokens[i:i+self.block_size]
            encoded = struct.pack(f">{self.block_size}I", *block)
            parent = hashlib.sha256(parent + encoded).digest()
            yield parent

    def submit(self, tokens, namespace="model=fixed;adapter=none;tenant=one"):
        keys = list(self.keys(tokens, namespace))
        matched = 0
        for key in keys:
            if key not in self.blocks:
                break
            matched += 1
        reused = matched * self.block_size
        evictions = 0
        for key in keys:
            self.blocks[key] = None
            self.blocks.move_to_end(key)
            if len(self.blocks) > self.capacity:
                self.blocks.popitem(last=False)
                evictions += 1
        return RequestResult(len(tokens), reused, len(tokens)-reused, evictions)


def prompt(i, variable_offset=8192, common_tokens=8192, unique_tokens=128):
    """Move the same per-request variable token, preserving the token multiset.

    Common tokens are synthetic identifiers. The remaining question tokens
    are unique for each request and come after the last common token.
    """
    if not (0 <= variable_offset <= common_tokens and unique_tokens >= 1):
        raise ValueError("invalid offset or unique token count")
    common = list(range(1000, 1000 + common_tokens))
    variable = 1_000_000 + i
    question = list(range(2_000_000 + i*unique_tokens,2_000_000 + i*unique_tokens+unique_tokens-1))
    return common[:variable_offset]+[variable]+common[variable_offset:]+question


def run_workload(requests, offset, block_size, capacity, common=8192, unique=128):
    cache = PrefixCache(block_size, capacity)
    rows = []
    for i in range(requests):
        r = cache.submit(prompt(i, offset, common, unique))
        rows.append({"request":i+1,**r.__dict__})
    total = sum(r["total_tokens"] for r in rows)
    reused = sum(r["reused_tokens"] for r in rows)
    new = total - reused
    return {"requests":requests,"variable_offset":offset,
            "block_size":block_size,"capacity_blocks":capacity,
            "common_tokens":common,"unique_tokens":unique,
            "total_prompt_tokens":total,"reused_tokens":reused,
            "new_prefill_positions":new,"reuse_fraction":reused/total,
            "cold_request_new_positions":rows[0]["new_tokens"],
            "second_request_reused_positions":rows[1]["reused_tokens"] if requests>1 else None,
            "evictions":sum(r["evictions"] for r in rows),"per_request":rows}


def softmax(a):
    x=np.exp(a-a.max(axis=-1,keepdims=True))
    return x/x.sum(axis=-1,keepdims=True)


def toy_attention(seed=42, d=16):
    """Two residual, single-head causal attention layers; no trained weights."""
    rng=np.random.default_rng(seed)
    embeddings=rng.normal(size=(16,d))
    weights=[tuple(rng.normal(size=(d,d))/np.sqrt(d) for _ in range(3)) for _ in range(2)]
    def forward(ids):
        x=embeddings[np.array(ids)].copy()
        saved=[]
        for wq,wk,wv in weights:
            q,k,v=x@wq,x@wk,x@wv
            s=q@k.T/np.sqrt(d)
            s[np.triu(np.ones(s.shape,dtype=bool),k=1)]=-np.inf
            saved.append((k.copy(),v.copy()))
            x=x+softmax(s)@v
        return saved
    # Identical document IDs occupy identical positions, but different history.
    a=forward([0,2,3,4,5,6]); b=forward([1,2,3,4,5,6])
    # Identical prefix followed by a different final token.
    c=forward([0,2,3,4,5,7])
    def maxdiff(x,y,sl):
        return max(float(np.max(np.abs(x[i][sl]-y[i][sl]))) for i in (0,1))
    return {"seed":seed,"dtype":"float64","head_dim":d,
            "same_document_different_history_max_kv_difference_by_layer":
             [maxdiff(x,y,slice(1,None)) for x,y in zip(a,b)],
            "same_prefix_different_suffix_max_kv_difference_by_layer":
             [maxdiff(x,y,slice(None,-1)) for x,y in zip(a,c)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests",type=int,default=100)
    p.add_argument("--block-size",type=int,default=16)
    p.add_argument("--capacity",type=int,default=2048)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    if a.requests<2 or a.block_size<1 or a.capacity<0:
        p.error("requests >= 2, block size >= 1, capacity >= 0 required")
    a.out.mkdir(parents=True,exist_ok=True)
    runs={name:run_workload(a.requests,offset,a.block_size,a.capacity)
          for name,offset in [("personal_field_early",64),("personal_field_late",8192)]}
    sweep=[run_workload(a.requests,offset,a.block_size,a.capacity)
           for offset in (0,16,64,512,2048,4096,8192)]
    capacity_sweep=[run_workload(a.requests,8192,a.block_size,c)
                    for c in (0,256,512,520,600,1024,2048)]
    def summary(r): return {k:v for k,v in r.items() if k!="per_request"}
    output={"environment":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()},
            "description":"Deterministic sequential synthetic prompt positions, not GPU timings.",
            "main":{k:summary(v) for k,v in runs.items()},
            "per_request":{k:v["per_request"] for k,v in runs.items()},
            "offset_sweep":[summary(r) for r in sweep],
            "capacity_sweep":[summary(r) for r in capacity_sweep],
            "toy_attention":toy_attention(),
            "early_to_late_new_prefill_position_ratio":runs["personal_field_early"]["new_prefill_positions"]/runs["personal_field_late"]["new_prefill_positions"]}
    (a.out/"results.json").write_text(json.dumps(output,indent=2)+"\n")
    for name,rows in [("offset_sweep",output["offset_sweep"]),("capacity_sweep",output["capacity_sweep"])]:
        with (a.out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:v for k,v in output.items() if k not in ("per_request",)},indent=2))


if __name__=="__main__":
    main()
