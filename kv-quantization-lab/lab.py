"""Groupwise packed KV quantization on synthetic attention tensors.
No trained model, CUDA kernel, or actual inference throughput benchmark.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import csv
from dataclasses import dataclass
import json
import math
import platform
from pathlib import Path
import numpy as np


def pack(codes,bits):
    if bits not in (2,4,8):raise ValueError("only 2, 4 and 8 bits")
    a=np.asarray(codes,dtype=np.uint8).ravel()
    per=8//bits
    if len(a)%per or np.any(a>=(1<<bits)) and bits<8:
        raise ValueError("codes do not fit packing")
    if bits==8:return a.copy()
    return np.bitwise_or.reduce(a.reshape(-1,per) << (np.arange(per,dtype=np.uint8)*bits),axis=1).astype(np.uint8)


def unpack(payload,bits):
    if bits not in (2,4,8):raise ValueError("only 2, 4 and 8 bits")
    a=np.asarray(payload,dtype=np.uint8).ravel()
    per=8//bits
    if bits==8:return a.copy()
    return ((a[:,None] >> (np.arange(per,dtype=np.uint8)*bits)) & ((1<<bits)-1)).ravel().astype(np.uint8)


@dataclass
class Quantized:
    data:np.ndarray
    minimum:np.ndarray
    scale:np.ndarray
    shape:tuple
    layout:str
    bits:int
    group:int

    @property
    def nbytes(self):
        return self.data.nbytes+self.minimum.nbytes+self.scale.nbytes

    def dequantize(self):
        q=unpack(self.data,self.bits).reshape(-1,self.group).astype(np.float32)
        restored=(q*self.scale+self.minimum)
        n,d=self.shape
        return restored.reshape(n,d) if self.layout=="token" else restored.reshape(d,n).T


def quantize(x,bits,layout,group=32):
    a=np.asarray(x,dtype=np.float32)
    if a.ndim!=2 or min(a.shape)<1 or bits not in (2,4,8) or layout not in ("token","channel"):
        raise ValueError("expected nonempty 2D array, 2/4/8 bits, token/channel layout")
    if group<1 or (a.shape[1] if layout=="token" else a.shape[0])%group or group%(8//bits):
        raise ValueError("group must divide the selected axis and packing unit")
    vectors=a if layout=="token" else a.T
    groups=np.ascontiguousarray(vectors).reshape(-1,group)
    lo=groups.min(axis=1,keepdims=True)
    hi=groups.max(axis=1,keepdims=True)
    levels=(1<<bits)-1
    scale=(hi-lo)/levels
    safe=np.where(scale==0,1,scale)
    codes=np.clip(np.rint((groups-lo)/safe),0,levels).astype(np.uint8)
    return Quantized(pack(codes,bits),lo,scale,a.shape,layout,bits,group)


def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def attention(q,k,v):
    probs=softmax(q@k.T/np.sqrt(k.shape[1]))
    return probs,probs@v


def relative_l2(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))


def make_tensors(seed,tokens,head_dim,queries,distribution):
    rng=np.random.default_rng(seed)
    k=rng.standard_normal((tokens,head_dim)).astype(np.float32)
    v=rng.standard_normal((tokens,head_dim)).astype(np.float32)
    q=rng.standard_normal((queries,head_dim)).astype(np.float32)
    if distribution=="axis_outliers":
        # Fixed high-variance channels in K, high-variance rows in V.
        k[:,::16]*=12.0
        v[::8,:]*=8.0
        # Reduce query amplitude on the extreme K channels; no learned weights.
        q[:,::16]*=.5
    elif distribution!="iid":
        raise ValueError("unknown distribution")
    return q,k,v


def experiment(seed,tokens,head_dim,queries,group,distribution):
    q,k,v=make_tensors(seed,tokens,head_dim,queries,distribution)
    p0,y0=attention(q,k,v)
    rows=[]
    for bits in (2,4,8):
        representations={(name,layout):quantize(x,bits,layout,group) for name,x in (("key",k),("value",v)) for layout in ("token","channel")}
        restored={key:value.dequantize() for key,value in representations.items()}
        for kl in ("token","channel"):
            for vl in ("token","channel"):
                ka,va=restored[("key",kl)],restored[("value",vl)]
                prob,y=attention(q,ka,va)
                kp,vp=representations[("key",kl)],representations[("value",vl)]
                kl_div=np.sum(p0*(np.log(np.maximum(p0,1e-30))-np.log(np.maximum(prob,1e-30))),axis=1)
                rows.append({"seed":seed,"distribution":distribution,"bits":bits,"key_layout":kl,"value_layout":vl,
                             "key_relative_l2":relative_l2(ka,k),"value_relative_l2":relative_l2(va,v),
                             "output_relative_l2":relative_l2(y,y0),"attention_mean_kl":float(kl_div.mean()),
                             "attention_top1_agreement":float(np.mean(prob.argmax(-1)==p0.argmax(-1))),
                             "packed_bytes":kp.data.nbytes+vp.data.nbytes,
                             "metadata_bytes":kp.minimum.nbytes+kp.scale.nbytes+vp.minimum.nbytes+vp.scale.nbytes,
                             "total_bytes":kp.nbytes+vp.nbytes,
                             "fp16_payload_bytes":2*(k.size+v.size)})
    return rows


def aggregate(rows):
    result=[]
    for dist in ("axis_outliers","iid"):
        for bits in (2,4,8):
            for k in ("token","channel"):
                for v in ("token","channel"):
                    group=[r for r in rows if (r["distribution"],r["bits"],r["key_layout"],r["value_layout"])==(dist,bits,k,v)]
                    x={"distribution":dist,"bits":bits,"key_layout":k,"value_layout":v,"seeds":len(group)}
                    for field in ("key_relative_l2","value_relative_l2","output_relative_l2","attention_mean_kl","attention_top1_agreement"):
                        a=np.array([r[field] for r in group])
                        x["mean_"+field]=float(a.mean())
                        x["sd_"+field]=float(a.std(ddof=1)) if len(a)>1 else 0.
                    for field in ("packed_bytes","metadata_bytes","total_bytes","fp16_payload_bytes"):
                        x[field]=group[0][field]
                    x["fp16_payload_compression"]=x["fp16_payload_bytes"]/x["total_bytes"]
                    result.append(x)
    return result


def model_budget(tokens,bits,group=32,residual=0):
    """Analytical Qwen2.5-7B, 28 layers, 4 KV heads, head dim 128.
    Assumes both selected grouping axes divide dimensions, 8-byte metadata/group.
    Returns a lower-level payload estimate; no runtime allocator overhead.
    """
    if residual<0 or residual>tokens or (tokens-residual)%group or 128%group:
        raise ValueError("quantized length and head dimension must divide group")
    elements_per_position=2*28*4*128
    old=(tokens-residual)*elements_per_position
    raw=old*bits//8
    meta=(old//group)*8
    return {"tokens":tokens,"bits":bits,"residual_tokens":residual,
            "payload_bytes":raw,"metadata_bytes":meta,
            "residual_fp16_bytes":residual*elements_per_position*2,
            "total_bytes":raw+meta+residual*elements_per_position*2,
            "fp16_bytes":tokens*elements_per_position*2}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(42,52)))
    p.add_argument("--tokens",type=int,default=512)
    p.add_argument("--head-dim",type=int,default=64)
    p.add_argument("--queries",type=int,default=32)
    p.add_argument("--group",type=int,default=32)
    p.add_argument("--out",type=Path,default=Path("results"))
    a=p.parse_args()
    if min(a.tokens,a.head_dim,a.queries,a.group)<1 or a.tokens%a.group or a.head_dim%a.group or a.group%4:
        p.error("positive dimensions, group divisible by 4, token and head dimensions divisible by group")
    rows=[]
    for d in ("axis_outliers","iid"):
        for s in a.seeds:rows.extend(experiment(s,a.tokens,a.head_dim,a.queries,a.group,d))
    summary=aggregate(rows)
    budgets=[model_budget(t,b,32,residual=r) for t in (4096,16384,32768,65536) for b in (2,4,8) for r in (0,128)]
    result={"environment":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()},
            "settings":{"seeds":a.seeds,"tokens":a.tokens,"head_dim":a.head_dim,"queries":a.queries,"group":a.group},
            "summary":summary,"per_seed":rows,"qwen2_5_7b_analytical":budgets,
            "note":"Synthetic float32 attention; packed uint8 code buffers plus float32 min/scale; not real-model quality or GPU measurements."}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    for name,records in (("summary",summary),("per_seed",rows),("qwen_budget",budgets)):
        with (a.out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(json.dumps({"environment":result["environment"],"settings":result["settings"],"summary":summary},indent=2))


if __name__=="__main__":
    main()
