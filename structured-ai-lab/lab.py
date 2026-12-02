"""Offline fault-injection demonstration, NOT a language-model benchmark."""
import json, random, math
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError
class Ticket(BaseModel):
    model_config=ConfigDict(extra='forbid', strict=True)
    customer_name: str | None
    product: Literal['billing','shipping','technical','account'] | None
    issue_summary: str = Field(min_length=1,max_length=200)
    urgency: Literal['low','medium','high'] | None

def parse(text):
    return Ticket.model_validate_json(text)

def dataset(n=240):
    rng=random.Random(42)
    rows=[]
    for i in range(n):
        name=None if i%7==0 else f'Customer {i}'
        category=rng.choice(['billing','shipping','technical','account']) if i%11 else None
        urgency=rng.choice(['low','medium','high']) if i%5 else None
        summary=f'Issue reference {i}'
        truth=dict(customer_name=name,product=category,issue_summary=summary,urgency=urgency)
        message=f'{name or "Anonymous"}: {summary}. Category: {category or "not stated"}. Urgency: {urgency or "not stated"}.'
        rows.append(dict(id=i,message=message,truth=truth))
    return rows

def mock(row,mode):
    # Paired semantic errors, intentionally injected, not measured model behavior.
    i=row['id']; obj=dict(row['truth'])
    if i%6==0: obj['urgency']='high' if obj['urgency']!='high' else 'low'
    if mode=='free':
        if i%4==0: return 'Here is the ticket: '+json.dumps(obj)
        if i%4==1: obj.pop('product')
    return json.dumps(obj)

def evaluate(rows, generate):
    valid=exact=fields=0; records=[]
    for row in rows:
        raw=generate(row); pred=None
        try: pred=parse(raw).model_dump()
        except ValidationError: pass
        v=pred is not None; e=v and pred==row['truth']; f=sum(pred[k]==x for k,x in row['truth'].items()) if v else 0
        valid+=v; exact+=e; fields+=f
        records.append(dict(id=row['id'],valid=v,exact=e,field_matches=f,raw=raw))
    n=len(rows)
    return dict(n=n,valid=valid/n,exact=exact/n,field_accuracy=fields/(4*n),conditional_exact=exact/valid if valid else None,records=records)

def grammar_example():
    # At root A/B equally likely; valid suffix probability .1/.9.
    return {'local_mask':[.5,.5],'global_conditioned':[.1,.9]}

def main():
    import matplotlib.pyplot as plt
    root=Path(__file__).parent; (root/'figures').mkdir(exist_ok=True)
    rows=dataset(); out={m:evaluate(rows,lambda r:mock(r,m)) for m in ['free','schema']}
    out['grammar']=grammar_example(); (root/'results.json').write_text(json.dumps(out,indent=2))
    (root/'dataset.json').write_text(json.dumps(rows,indent=2))
    fig,ax=plt.subplots(figsize=(9,5)); xs=range(3)
    for j,m in enumerate(['free','schema']): ax.bar([x+(j-.5)*.34 for x in xs],[out[m][k]*100 for k in ['valid','exact','field_accuracy']],width=.34,label=m)
    ax.set_xticks(list(xs),['Schema valid','Exact record','All-field accuracy']);ax.set_ylim(0,110);ax.set_ylabel('% of records or fields');ax.set_title('Injected faults: valid structure does not guarantee correct values');ax.legend();fig.tight_layout();fig.savefig(root/'figures/reliability.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar([-.17,.83],[.5,.5],.34,label='Local masking');ax.bar([.17,1.17],[.1,.9],.34,label='Global conditioning');ax.set_xticks([0,1],['A','B']);ax.set_ylabel('Probability');ax.legend();ax.set_title('Same valid language, different sampling distributions');fig.tight_layout();fig.savefig(root/'figures/grammar.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));p=[i/100 for i in range(1,101)];ax.plot(p,[1/x for x in p]);ax.set_ylim(0,20);ax.set_xlabel('Probability of successful attempt');ax.set_ylabel('Expected attempts (iid, unlimited retries)');ax.set_title('The retry tax: analytical scenario');fig.tight_layout();fig.savefig(root/'figures/retries.png',dpi=180);plt.close(fig)
    print({m:{k:v for k,v in out[m].items() if k!='records'} for m in ['free','schema']})
if __name__=='__main__': main()
