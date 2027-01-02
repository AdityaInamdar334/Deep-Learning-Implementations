"""Toy illustration of visual-goal adaptation + fixed action decoder.
No robot or video diffusion model. All synthetic. NumPy only."""
import argparse, json
from pathlib import Path
import numpy as np

def simulate(seed, n=50):
    rng=np.random.default_rng(seed)
    # The actuator-to-observation map is unknown to the policy.
    M=np.array([[1.1,.35],[-.25,.85]])
    source_actions=rng.normal(0,.5,(1000,2))
    source_displacements=source_actions @ M.T + rng.normal(0,.015,(1000,2))
    decoder=np.linalg.lstsq(source_displacements, source_actions,rcond=None)[0]
    # Novel goals, known visually (the instruction specifies the destination).
    angles=np.linspace(0,2*np.pi,24,endpoint=False)
    goals=np.column_stack([np.cos(angles),np.sin(angles)])
    # Each hallucinated path is an endpoint proxy. A weak prior is biased.
    prior=goals*.42 + rng.normal(0,.19,goals.shape)
    predictions={k:[] for k in ('baseline','random','filtered')}
    accepted=[]
    for goal,p in zip(goals,prior):
        good=rng.random(n)<.30
        candidates=np.where(good[:,None],goal,p)+rng.normal(0,.24,(n,2))
        # An idealized goal checker observes candidate endpoints, not actions.
        mask=np.linalg.norm(candidates-goal,axis=1)<.32
        count=int(mask.sum())
        accepted.append(count/n)
        if count:
            random_set=candidates[rng.choice(n,count,replace=False)]
            # Equal sample budget; fit an endpoint estimate (least squares mean).
            random_est=random_set.mean(0)
            filtered_est=candidates[mask].mean(0)
        else:
            random_est=filtered_est=p
        for k,v in [('baseline',p),('random',random_est),('filtered',filtered_est)]:
            predictions[k].append(v)
    result={}
    # Shared execution noise for fair comparison.
    noise=rng.normal(0,.045,(len(goals),100,2))
    for k,est in predictions.items():
        est=np.array(est)
        commands=est@decoder
        actual=(commands@M.T)[:,None,:]+noise
        errors=np.linalg.norm(actual-goals[:,None,:],axis=-1)
        result[k]={'success_rate':float((errors<.25).mean()),'mean_endpoint_error':float(errors.mean())}
    result['accepted_fraction']=float(np.mean(accepted))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46]);ap.add_argument('--candidates',type=int,default=50);ap.add_argument('--out',default='results.json');args=ap.parse_args()
    runs=[simulate(s,args.candidates) for s in args.seeds]
    mean={k:{m:float(np.mean([r[k][m] for r in runs])) for m in runs[0][k]} for k in ('baseline','random','filtered')}
    payload={'seeds':args.seeds,'candidates_per_goal':args.candidates,'mean':mean,'mean_acceptance':float(np.mean([r['accepted_fraction'] for r in runs])),'runs':runs}
    Path(args.out).write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload['mean'],indent=2)); print('Mean acceptance:',payload['mean_acceptance'])
if __name__=='__main__': main()
