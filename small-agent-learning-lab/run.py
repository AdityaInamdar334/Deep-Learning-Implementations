"""Sequential local model runner. See README for tested scope and profiles."""
import argparse, contextlib, gc, importlib.metadata, json, math, os, platform
from pathlib import Path
import random, statistics, time
from tasks import build, js, oracle_examples, retrieve, run_task, trajectory

MODELS={"lfm":"LiquidAI/LFM2.5-1.2B-Instruct","qwen":"Qwen/Qwen3.5-0.8B"}
ARMS=("frozen","retry","notes","retrieve_teach","retrieve_judge",
      "lora_teach","lora_judge","lora_balanced")

class HF:
    def __init__(self, key, args, training):
        import torch
        import transformers as tf
        self.torch=torch; self.args=args; self.device=args.device; self.key=key
        if self.device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu only for a tiny pilot.")
        torch.manual_seed(args.seed)
        if self.device=="cuda": torch.cuda.manual_seed_all(args.seed)
        dtype=torch.float32 if self.device=="cpu" else (
            torch.bfloat16 if args.dtype=="bf16" else torch.float16)
        self.dtype=dtype
        if self.device=="cuda" and dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unsupported. Use --dtype fp16.")
        model_id=MODELS[key]
        kw=dict(revision=args.revision,local_files_only=args.offline,trust_remote_code=False)
        self.tok=tf.AutoTokenizer.from_pretrained(model_id,**kw)
        cls=tf.AutoModelForCausalLM if key=="lfm" else getattr(tf,"Qwen3_5ForConditionalGeneration",None)
        if cls is None: raise RuntimeError("Install a Transformers release supporting Qwen3.5.")
        self.model=cls.from_pretrained(model_id,dtype=dtype,**kw).to(self.device)
        self.commit=getattr(self.model.config,"_commit_hash",None)
        self.model.eval()
        self.trainable=0; self.targets=[]; self.optimizer=None
        if training:
            from peft import LoraConfig, get_peft_model
            # Use only language projections. No vision or embedding layers.
            self.targets=[name for name,m in self.model.named_modules() if isinstance(m,torch.nn.Linear)
                          and name.rsplit(".",1)[-1] in {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}
                          and not any(s in name.lower() for s in ("visual","vision"))]
            if not self.targets: raise RuntimeError("No compatible language projections found.")
            self.model=get_peft_model(self.model,LoraConfig(r=args.rank,lora_alpha=2*args.rank,
                         lora_dropout=0,target_modules=self.targets,task_type="CAUSAL_LM"))
            # Keep optimizer and trainable adapters FP32 for stability.
            for p in self.model.parameters():
                if p.requires_grad:p.data=p.data.float()
            self.trainable=sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.optimizer=torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],lr=args.lr)
            if hasattr(self.model,"gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            if hasattr(self.model,"enable_input_require_grads"): self.model.enable_input_require_grads()
            self.model.eval()
        self.model.config.use_cache=True
    def sync(self):
        if self.device=="cuda": self.torch.cuda.synchronize()
    def prompt_ids(self,msg):
        kw={"enable_thinking":False} if self.key=="qwen" else {}
        rendered=self.tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,**kw)
        return self.tok(rendered,add_special_tokens=False).input_ids
    def generate(self,msg,max_new=None):
        torch=self.torch; ids=self.prompt_ids(msg)
        if len(ids)>self.args.max_prompt:
            raise RuntimeError(f"Prompt too long ({len(ids)}), increase --max-prompt; no silent truncation")
        x=torch.tensor([ids],device=self.device)
        self.sync();start=time.perf_counter()
        with torch.inference_mode():
            out=self.model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                    max_new_tokens=max_new or self.args.max_new,do_sample=False,
                    use_cache=True,pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
        self.sync();secs=time.perf_counter()-start
        fresh=out[0,len(ids):].tolist()
        return self.tok.decode(fresh,skip_special_tokens=True),dict(prompt_tokens=len(ids),generated_tokens=len(fresh),seconds=secs)
    def update(self,examples):
        if not examples:return dict(examples=0,steps=0,tokens=0,seconds=0,mean_loss=None)
        torch=self.torch; self.model.train(); self.model.config.use_cache=False
        self.optimizer.zero_grad(set_to_none=True)
        losses=[]; tokens=steps=0
        self.sync();start=time.perf_counter()
        try:
            # Batch size 1, no accumulated gradients; run one epoch at every checkpoint.
            for msg,answer in examples:
                p=self.prompt_ids(msg)
                target=self.tok(answer,add_special_tokens=False).input_ids+[self.tok.eos_token_id]
                if len(p)+len(target)>self.args.max_prompt:
                    raise RuntimeError("Training example too long, refusing silent truncation")
                x=torch.tensor([p+target],device=self.device)
                labels=torch.tensor([[-100]*len(p)+target],device=self.device)
                with torch.autocast(device_type="cuda",dtype=self.dtype,enabled=self.device=="cuda"):
                    loss=self.model(input_ids=x,attention_mask=torch.ones_like(x),labels=labels,use_cache=False).loss
                if not torch.isfinite(loss):raise RuntimeError("Non-finite training loss; try BF16 or lower learning rate")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],1.0,error_if_nonfinite=True)
                self.optimizer.step();self.optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach())); tokens+=len(p)+len(target);steps+=1
        finally:
            self.model.eval(); self.model.config.use_cache=True
        self.sync()
        return dict(examples=len(examples),steps=steps,tokens=tokens,
                    seconds=time.perf_counter()-start,mean_loss=statistics.mean(losses))
    def peak(self):
        return self.torch.cuda.max_memory_allocated()/2**20 if self.device=="cuda" else None
    def save(self,path):
        if self.optimizer is not None:self.model.save_pretrained(path)

def run_arm(key,arm,args,data):
    d=Path(args.output)/f"{key}-{arm}-seed{args.seed}"
    if d.exists():raise FileExistsError(f"{d} already exists; choose another --output")
    d.mkdir(parents=True)
    model=HF(key,args,arm.startswith("lora"))
    if args.device=="cuda":model.torch.cuda.reset_peak_memory_stats()
    bank=[];notes=[];pending=[];replay=[];updates=[];rng=random.Random(args.seed);metrics=[]
    def memory(q,h):
        if arm=="notes":return "\n".join(notes)
        if arm.startswith("retrieve"):return retrieve(bank,q)
        return ""
    def attempt(t):
        result=run_task(t,model.generate,memory)
        if arm=="retry" and not result["success"]:
            prev=result
            # One full task reset; one pass/fail verdict and previous attempt, no gold.
            feedback="Previous attempt failed. Review it and try again:\n"+prev["history"][:1000]
            result=run_task(t,model.generate,lambda q,h:feedback)
            result["first_attempt"]=prev["turns"];result["first_success"]=prev["success"]
        else:result["first_success"]=result["success"]
        return result
    def log(r,stage,step):
        r["stage"]=stage;r["step"]=step
        with (d/"per_task.jsonl").open("a") as f:f.write(js(r)+"\n")
        turns=r["turns"]+r.get("first_attempt",[])
        metrics.append(dict(stage=stage,step=step,split=r["split"],task_id=r["task_id"],
                            success=r["success"],first_success=r["first_success"],overcall=r["overcall"],
                            valid_calls=r["valid_calls"],total_turns=r["total_turns"],
                            seconds=sum(t["seconds"] for t in turns),
                            prompt_tokens=sum(t["prompt_tokens"] for t in turns),
                            generated_tokens=sum(t["generated_tokens"] for t in turns)))
    def evaluate(step):
        for split in ("probe","transfer","abstain"):
            for t in data[split]:log(attempt(t),"eval",step)
        print(key,arm,"evaluated",step,flush=True)
    evaluate(0)
    for i,t in enumerate(data["practice"],1):
        r=attempt(t); log(r,"practice",i)
        teacher=oracle_examples(t)
        if arm=="notes":
            prompt=[{"role":"system","content":"Write one specific reusable inventory API lesson, under 25 words. Include the exact function or argument when relevant. Never repeat an item ID."},
                    {"role":"user","content":f"Attempt:\n{r['history']}\nPassed: {bool(r['success'])}\nCorrect calls: {js(t.gold)}"}]
            note,m=model.generate(prompt,max_new=64)
            note=" ".join(note.split()[:25])
            if note and note not in notes:notes.append(note)
            notes=notes[-6:]
            updates.append(dict(step=i,lesson=note,**m))
        if arm.startswith("retrieve") and (arm=="retrieve_teach" or r["success"]):
            ex=teacher if arm=="retrieve_teach" else r["examples"]
            bank.append((" ".join(t.turns),trajectory(t,ex)))
        if arm.startswith("lora") and (arm!="lora_judge" or r["success"]):
            pending.extend(r["examples"] if arm=="lora_judge" else teacher)
        if arm.startswith("lora") and (i%args.update_every==0 or i==len(data["practice"])):
            batch=list(pending)+rng.sample(replay,min(len(replay),args.replay*len(pending)))
            if arm=="lora_balanced" and batch:
                # Replace roughly 25% of examples with abstention training; same number of updates.
                count=max(1,len(batch)//4)
                no=data["abstain_train"]
                for j,pos in enumerate(rng.sample(range(len(batch)),count)):
                    batch[pos]=oracle_examples(no[(i*3+j)%len(no)])[0]
            rng.shuffle(batch)
            updates.append(dict(step=i,**model.update(batch)))
            replay.extend(pending);pending.clear()
        if i==len(data["practice"]) or i%args.eval_every==0:evaluate(i)
    model.save(d/"adapter")
    (d/"updates.json").write_text(json.dumps(updates,indent=2))
    (d/"memory.json").write_text(json.dumps({"notes":notes,"retrieved":bank},indent=2))
    import csv
    with (d/"per_task.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    meta={"model":MODELS[key],"commit":model.commit,"arm":arm,"args":vars(args),
          "trainable":model.trainable,"targets":model.targets,"peak_allocated_mib":model.peak(),
          "platform":platform.platform(),"versions":{p:importlib.metadata.version(p) for p in ("torch","transformers","peft","accelerate")},
          "gpu":model.torch.cuda.get_device_name() if args.device=="cuda" else None}
    (d/"metadata.json").write_text(json.dumps(meta,indent=2))
    del model;gc.collect()
    if args.device=="cuda":
        import torch
        torch.cuda.empty_cache()
    print("DONE",d,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",nargs="+",choices=list(MODELS),default=list(MODELS))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--seed",type=int,default=42);p.add_argument("--practice",type=int,default=24)
    p.add_argument("--test",type=int,default=12);p.add_argument("--update-every",type=int,default=8)
    p.add_argument("--eval-every",type=int,default=12);p.add_argument("--replay",type=int,default=1)
    p.add_argument("--rank",type=int,default=8);p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--max-prompt",type=int,default=2048);p.add_argument("--max-new",type=int,default=96)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--dtype",choices=["bf16","fp16"],default="bf16")
    p.add_argument("--revision",default="main");p.add_argument("--offline",action="store_true")
    p.add_argument("--output",default="results")
    args=p.parse_args()
    if min(args.practice,args.test,args.update_every,args.eval_every)<1:p.error("positive counts required")
    data=build(args.seed,args.practice,args.test)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    from dataclasses import asdict
    manifest=root/f"tasks-seed{args.seed}.json"
    serialized=json.dumps({k:[asdict(t) for t in v] for k,v in data.items()},indent=2)
    if manifest.exists() and manifest.read_text()!=serialized:raise RuntimeError("Existing dataset differs")
    manifest.write_text(serialized)
    for key in args.models:
        for arm in args.arms:run_arm(key,arm,args,data)
if __name__=="__main__":main()
