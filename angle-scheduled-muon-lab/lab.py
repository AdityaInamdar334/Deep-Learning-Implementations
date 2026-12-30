"""Inspect relative update size with exact SVD on a scale-invariant toy model."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

DIN, DOUT = 12, 8

def fro(x):
    return float(np.linalg.norm(x))

def orthogonal_direction(momentum):
    """Exact thin SVD polar direction, not fast production Newton-Schulz."""
    if not np.any(momentum):
        return np.zeros_like(momentum)
    u, _, vh = np.linalg.svd(momentum, full_matrices=False)
    return u @ vh

def absolute_delta(direction, step_norm):
    n = fro(direction)
    return -step_norm * direction / n if n else np.zeros_like(direction)

def angular_delta(weight, direction, theta):
    return absolute_delta(direction, theta * fro(weight))

def angular_step(weight, delta):
    n = fro(weight)
    return fro(delta) / n if n else 0.0

def angle_degrees(weight, delta):
    w1 = weight + delta
    n = fro(weight)*fro(w1)
    if not n:
        return float("nan")
    # For small angles, atan2 using the radial/tangential decomposition
    # is numerically stable relative to arccos.
    unit = weight / fro(weight)
    radial = float(np.sum(w1*unit))
    tangent = fro(w1 - radial*unit)
    return math.degrees(math.atan2(tangent, radial))

def normalize_rows(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero output cannot be normalized")
    return x/n, n

def loss_grad(w,x,y):
    z = x @ w.T
    pred,n = normalize_rows(z)
    diff = pred-y
    loss = float(np.mean(np.sum(diff**2,axis=1))/2)
    # derivative through L2 normalization
    dz = (diff - pred*np.sum(pred*diff,axis=1,keepdims=True))/n/len(x)
    return loss,dz.T@x

def make_data(seed):
    rng=np.random.default_rng(seed)
    teacher=rng.normal(size=(DOUT,DIN))
    xtrain=rng.normal(size=(512,DIN))
    xtest=rng.normal(size=(512,DIN))
    ytrain,_=normalize_rows(xtrain@teacher.T)
    ytest,_=normalize_rows(xtest@teacher.T)
    w=rng.normal(size=(DOUT,DIN)); w/=fro(w)
    return w,xtrain,ytrain,xtest,ytest

def target_schedule(step, total, peak=0.02, decay=0.5, transition=1):
    """Simple power-law target; q(t)=1 and rising exponent zero for this lab."""
    if not (1 <= step <= total and 1 <= transition <= total):
        raise ValueError("invalid step")
    return peak*max(1,step/transition)**(-decay)

def train(seed,scale,mode,steps,theta,beta):
    w,x,y,xt,yt=make_data(seed)
    w=w*scale
    velocity=np.zeros_like(w)
    rows=[]
    for step in range(1,steps+1):
        loss,grad=loss_grad(w,x,y)
        velocity=beta*velocity+(1-beta)*grad
        d=orthogonal_direction(velocity)
        target=target_schedule(step,steps,peak=theta,decay=0.5,transition=max(1,steps//10)) if mode=="asm_decay" else theta
        if mode=="fixed":
            # For this fixed-shaped matrix, equivalent to a constant norm
            # eta * sqrt(rank); eta = theta/sqrt(DOUT).
            delta=absolute_delta(d,theta)
        elif mode in ("asm","asm_decay"):
            delta=angular_delta(w,d,target)
        else:
            raise ValueError("unknown mode")
        rows.append({"seed":seed,"scale":scale,"mode":mode,"step":step,
          "train_loss":loss,"test_loss":loss_grad(w,xt,yt)[0],"weight_norm":fro(w),
          "update_norm":fro(delta),"relative_step":angular_step(w,delta),
          "actual_angle_deg":angle_degrees(w,delta),"target":target})
        w+=delta
    return rows, {"seed":seed,"scale":scale,"mode":mode,"initial_test_loss":rows[0]["test_loss"],
          "final_test_loss":loss_grad(w,xt,yt)[0],"first_relative_step":rows[0]["relative_step"],
          "last_relative_step":rows[-1]["relative_step"],"final_weight_norm":fro(w)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--theta",type=float,default=.02)
    p.add_argument("--beta",type=float,default=.9)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--scales",type=float,nargs="+",default=[1,4,16])
    p.add_argument("--output",type=Path,default=Path("results"))
    a=p.parse_args()
    if a.steps<1 or a.theta<=0 or not 0<=a.beta<1 or any(s<=0 for s in a.scales):
        p.error("invalid experiment settings")
    a.output.mkdir(parents=True,exist_ok=True)
    history=[]; summaries=[]
    for seed in a.seeds:
        for scale in a.scales:
            for mode in ["fixed","asm","asm_decay"]:
                rows,summary=train(seed,scale,mode,a.steps,a.theta,a.beta)
                history.extend(rows);summaries.append(summary)
    for name,rows in [("trace.csv",history),("runs.csv",summaries)]:
        with (a.output/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregate=[]
    for scale in a.scales:
        for mode in ["fixed","asm","asm_decay"]:
            ss=[s for s in summaries if s["scale"]==scale and s["mode"]==mode]
            row={"scale":scale,"mode":mode}
            for k in ["initial_test_loss","final_test_loss","first_relative_step","last_relative_step","final_weight_norm"]:
                vals=[s[k] for s in ss]
                row[k+"_mean"]=float(np.mean(vals));row[k+"_std"]=float(np.std(vals))
            aggregate.append(row)
            print(f"{scale:>4g}x {mode:<9} first r={row['first_relative_step_mean']:.5f} last r={row['last_relative_step_mean']:.5f} held-out loss={row['final_test_loss_mean']:.5f} (sd={row['final_test_loss_std']:.5f})")
    report={"steps":a.steps,"theta":a.theta,"beta":a.beta,"seeds":a.seeds,"scales":a.scales,
            "model":"row-normalized linear map, 8x12, 96 weights","aggregate":aggregate}
    (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
