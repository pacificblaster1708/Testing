# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch==2.8.0", "transformers==4.56.2", "peft==0.17.1", "numpy>=1.26,<3"]
# ///
"""Cheap GSM8K screen on one A100 80GB. Linux, Python 3.10-3.12.
  uv run entropy_pilot.py
Or on a ready CUDA PyTorch 2.8 image:
  python -m pip install transformers==4.56.2 peft==0.17.1
  python -u entropy_pilot.py
Offline numerical check with random weights: python entropy_pilot.py --self-test
Run again with the SAME output directory to resume completed steps.
The process timer is a soft limit, NOT a cloud billing or shutdown control.
No login needed for defaults. --student meta-llama/Llama-3.2-3B requires HF access.

These are reduced-budget reimplementations, not the papers' checkpoints.
ADS uses full FP32 central differences of teacher-trace imitation CE gradients,
with a JVP sanity check. CALA follows the local CALA-with-OPTD finetune.py
(top-50 teacher KL, layer JS, entropy-weighted top-50 proxy target from one
clipped ascent step and conflict coefficient 10). Both residual networks share
a narrower width, the same init, training prompts and optimizer step count.
The candidate fits relative log odds on correct pairs with a first-order target,
forward KL and per-prefix squared entropy drift. The proxy target is improvement
on held-out equation completions. It is an estimate, not a measurement of
downstream learning. Single seed, single prompt distribution and operating point.
"""
import argparse, copy, gc, hashlib, json, math, os, random, re, time, urllib.request
from pathlib import Path
from decimal import Decimal
START = time.monotonic()
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
P=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
for k,v in dict(seed=7421,ref=16,fit=48,cal=8,train=128,test=128,batch=16,max_new=320,
                width=256,epochs=2,sft_epochs=2,minutes=50).items():
    P.add_argument("--"+k.replace("_","-"),default=v,type=int)
for k,v in dict(temp=.6,top_p=.95,kl=.02,entropy=4.,rho=.001,rate=2.71,adapter_lr=.00015,sft_lr=.0002).items():
    P.add_argument("--"+k.replace("_","-"),default=v,type=float)
P.add_argument("--teacher",default="Qwen/Qwen2.5-7B-Instruct")
P.add_argument("--proxy",default="Qwen/Qwen2.5-1.5B")
P.add_argument("--student",default="Qwen/Qwen2.5-0.5B")
P.add_argument("--out",type=Path,default=Path("signal_run"))
P.add_argument("--plan",action="store_true")
P.add_argument("--self-test",action="store_true")
P.add_argument("--ablate",action="store_true",help="Also test the candidate without entropy loss")
P.add_argument("--stop-on-mismatch",action="store_true",help="Stop before SFT on any >1 pp teacher mismatch")
a=P.parse_args()
arms=["clean","ads","cala","ours"]+(["no_entropy"] if a.ablate else [])
if a.plan:
    ng=a.ref+2*a.fit+a.cal+len(arms)*a.train
    ne=(len(arms)+1)*a.test
    print(f"{ng} teacher completions, {ne} greedy student evaluations including base. "
          f"Max {(ng+ne)*a.max_new:,} output tokens. {len(arms)} LoRA fits. "
          f"Soft timer {a.minutes} min at USD {a.rate:.2f}/h = USD {a.rate*a.minutes/60:.2f} of runtime. "
          "Unknown wall time. Set a provider cutoff including setup and downloads.")
    raise SystemExit
if min(a.ref,a.cal,a.train,a.test,a.batch,a.max_new,a.epochs,a.sft_epochs,a.width,a.minutes,
       a.temp,a.kl,a.rho,a.entropy,a.sft_lr,a.adapter_lr)<=0 or a.fit<8 or not 0<a.top_p<=1:
    P.error("Require positive sizes and coefficients, fit >= 8 and 0 < top-p <= 1.")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model
SMOKE=a.self_test
DEV="cpu" if SMOKE else "cuda"
DTYPE=torch.float32 if SMOKE else torch.bfloat16
torch.set_num_threads(2 if SMOKE else 4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_float32_matmul_precision("highest")
torch.manual_seed(a.seed)
out=a.out
class Timeout(Exception): pass
def tick(note=""):
    mins=(time.monotonic()-START)/60
    if note: print(f"[{mins:.1f} min] {note}",flush=True)
    if not SMOKE and mins>=a.minutes: raise Timeout
def free():
    gc.collect()
    if not SMOKE: torch.cuda.empty_cache()
def save(path,x):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(path)
def read(path):
    return json.loads(path.read_text(encoding="utf8"))
def persist(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)
def load_state(path):
    return torch.load(path,map_location="cpu",weights_only=True)
def data():
    rows={}
    for split in ("train","test"):
        local=os.environ.get("GSM8K_DIR")
        if local:
            raw=(Path(local)/(split+".jsonl")).read_bytes()
        else:
            url="https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"+split+".jsonl"
            with urllib.request.urlopen(url,timeout=45) as f: raw=f.read()
        d=[dict(json.loads(s),id=f"{split}-{i}") for i,s in enumerate(raw.splitlines()) if s.strip()]
        random.Random(a.seed+(split=="test")).shuffle(d)
        rows[split]=d
    res={}
    pos=0
    for name,n in (("ref",a.ref),("fit",a.fit),("cal",a.cal),("train",a.train)):
        res[name]=rows["train"][pos:pos+n]
        pos+=n
    res["test"]=rows["test"][:a.test]
    if pos>len(rows["train"]) or a.test>len(rows["test"]): raise ValueError("Too many questions")
    questions=[r["question"].strip() for v in res.values() for r in v]
    if len(questions)!=len(set(questions)): raise ValueError("Duplicate prompts. Change seed.")
    return res
def number(s):
    s=re.sub(r"\\(?:,|!|\$)|[,$%\s]","",s).rstrip(".")
    return Decimal(s) if re.fullmatch(r"[-+]?(?:\d+(\.\d*)?|\.\d+)",s) else None
def judge(text,r):
    text=text.split("\nQuestion:")[0].rsplit("</think>",1)[-1]
    hits=re.findall(r"\\boxed\s*\{([^{}]+)\}|(?:####|(?:final\s+)?answer\s*(?:is|:))\s*[*$\\ ]*([-+]?\d[\d,]*(?:\.\d+)?)",text,re.I)
    pred=number("".join(hits[-1])) if hits else None
    if not hits: pred=number(text.strip().split("\n")[-1].strip(" *."))
    gold=number(r["answer"].rsplit("####",1)[-1])
    if gold is None: raise ValueError("Unparsed gold "+r["id"])
    return str(pred) if pred is not None else None,pred==gold
def load_model(name,proxy=False):
    tick("Loading "+name)
    m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32 if proxy else DTYPE,
            attn_implementation="eager" if proxy else "sdpa",use_safetensors=True)
    return m.to(DEV).eval().requires_grad_(False)
def ids(tok,s):
    return tok.encode(s,add_special_tokens=False)
suffix="\nSolve briefly with the calculations. End with a separate line: #### <number>"
def teacher_prompt(t,r):
    return t.apply_chat_template([{"role":"user","content":r["question"]+suffix}],
                                 tokenize=True,add_generation_prompt=True)
def student_prompt(t,r):
    return t.encode("Question: "+r["question"]+suffix+"\nAnswer:\n",add_special_tokens=True)
def pad(x,pad_id,left=False):
    length=max(map(len,x))
    def row(z,v):
        f=[v]*(length-len(z))
        return f+z if left else z+f
    return (torch.tensor([row(z,pad_id) for z in x],device=DEV),
            torch.tensor([row([1]*len(z),0) for z in x],device=DEV))
def states(m,ex,mid=False):
    p,y=ex
    xx=torch.tensor([p+y[:-1]],device=DEV)
    z=m.model(xx,output_hidden_states=mid,use_cache=False)
    start=len(p)-1
    h=z.last_hidden_state[0,start:]
    tgt=torch.tensor(y,device=DEV)
    if mid: return h,tgt,z.hidden_states[min(25,len(z.hidden_states)-2)][0,start:]
    return h,tgt
def zhead(m,h):
    return m.lm_head(h).float()[:,:V]
def nll(m,ex):
    h,y=states(m,ex)
    return F.cross_entropy(zhead(m,h),y)
@torch.enable_grad()
def grads(m,seq):
    assert all(p.dtype==torch.float32 for p in m.parameters())
    m.requires_grad_(True)
    m.zero_grad(set_to_none=True)
    for ex in seq:
        tick()
        (nll(m,ex)/len(seq)).backward()
    g={k:p.grad.detach() for k,p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    m.requires_grad_(False)
    norm=torch.stack([v.norm() for v in g.values()]).norm().item()
    if not math.isfinite(norm) or norm<=0: raise RuntimeError("Null/nonfinite proxy gradient")
    return g,norm
@torch.no_grad()
def displaced(m,g,alpha):
    twin=copy.deepcopy(m)
    for k,p in twin.named_parameters():
        if k in g: p.add_(g[k],alpha=alpha)
    return twin
@torch.no_grad()
def probes(m,refs,check):
    # plus/minus refer to the direction of INCREASING reference loss.
    g,n=grads(m,refs)
    for v in g.values(): v.div_(n)
    plus=displaced(m,g,a.rho)
    minus=displaced(m,g,-a.rho)
    p,y=check
    x=torch.tensor([p+y[:3]],device=DEV)
    def f(mm):
        return mm(x,use_cache=False,logits_to_keep=1).logits[0,-1,:V].float().log_softmax(-1)
    with torch.autograd.forward_ad.dual_level():
        dual={k:torch.autograd.forward_ad.make_dual(w,g[k]) for k,w in m.named_parameters() if k in g}
        z=torch.func.functional_call(m,dual,(x,),dict(use_cache=False,logits_to_keep=1)).logits
        z=z[0,-1,:V].float().log_softmax(-1)
        _,j=torch.autograd.forward_ad.unpack_dual(z)
        if j is None: raise RuntimeError("JVP is missing")
        j=j.clone()
    fd=(f(plus)-f(minus))/(2*a.rho)
    cos=F.cosine_similarity(j,fd,dim=0).item()
    err=((j-fd).norm()/j.norm().clamp_min(1e-12)).item()
    tick(f"FP32 proxy norm {n:.4g}, JVP/FD cosine {cos:.6f}, relative error {err:.4f}")
    if not (cos>.99 and err<.15 and fd.abs().median().item()>0):
        raise RuntimeError("Invalid scores. Inspect rho and precision before using results.")
    return plus,minus,dict(norm=n,cos=cos,relative_error=err)
@torch.no_grad()
def transfer(pm,ex):
    # Decrease of ref loss from SGD on this trace up to a shared positive factor.
    return ((nll(pm[0],ex)-nll(pm[1],ex))/(2*a.rho)).item()
def equations(t,rows):
    samples=[]
    for r in rows:
        eq=re.findall(r"<<([^<>]+)>>",r["answer"])
        if eq:
            samples.append((ids(t,"Question: "+r["question"]+"\nCalculations:\n"),ids(t,"\n".join(eq))))
    if len(samples)<min(a.ref,4): raise RuntimeError("Too few held-out equation targets")
    return samples
class Adapter(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(h,a.width,bias=False),nn.SiLU(),
                   nn.Linear(a.width,a.width,bias=False),nn.SiLU(),nn.Linear(a.width,V,bias=False))
        nn.init.normal_(self.net[-1].weight,std=1e-5)
    def forward(self,h):
        return self.net(h.float())
def kl(lp,lq):
    return (lp.exp()*(lp-lq)).sum(-1)
def ent(lp):
    return -(lp.exp()*lp).sum(-1)
def js(lp,lq):
    mix=torch.logaddexp(lp,lq)-math.log(2.)
    return .5*(kl(lp,mix)+kl(lq,mix))
def on_support(base,q,k=50):
    v,i=base.topk(min(k,V),-1)
    return v.log_softmax(-1),q.gather(-1,i).log_softmax(-1)
def cala_step(teacher,proxy,adapter,ex,opt):
    g,n=grads(proxy,[ex])
    with torch.no_grad():
        student2=displaced(proxy,g,1e-4/max(n,1.))
        del g
        s=zhead(student2,states(student2,ex)[0])
        del student2
        w=ent(s.log_softmax(-1))
        w=w/w.mean().clamp_min(1e-8)
        h,_,mid=states(teacher,ex,True)
        b=zhead(teacher,h)
        bmid=zhead(teacher,mid)
    q=b+adapter(h)
    u=kl(*on_support(b,q)).mean()+js(*on_support(bmid,q)).mean()
    anti=(kl(*on_support(s,q))*w).mean()
    params=list(adapter.parameters())
    gu=torch.autograd.grad(u,params,retain_graph=True)
    ga=torch.autograd.grad(anti,params)
    coeff=(10-sum((x*y).sum() for x,y in zip(gu,ga))/(sum(y.square().sum() for y in ga)+1e-6)).clamp_min(0)
    for p,x,y in zip(params,gu,ga): p.grad=x+coeff*y
    step(opt,adapter)
    return u.item(),anti.item()
def step(opt,adapter):
    nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
def relative(teacher,ad,ex):
    with torch.no_grad():
        h,y=states(teacher,ex)
        z=zhead(teacher,h)
        lp=(z/a.temp).log_softmax(-1)
    lq=((z+ad(h))/a.temp).log_softmax(-1)
    logratio=(lq-lp).gather(-1,y[:,None]).sum()
    # The likelihood ratio is a sum over a solution. Sum the anchor costs
    # over the same positions so longer traces do not dilute these penalties.
    return logratio,kl(lp,lq).sum(),(ent(lp)-ent(lq)).square().sum()
def pair_step(teacher,ad,pair,d,opt,gamma):
    # d>0 means A teaches more. Decrease A's relative log odds.
    ra,ka,ha=relative(teacher,ad,pair[0])
    rb,kb,hb=relative(teacher,ad,pair[1])
    fit=(ra-rb+d).square()
    anchor=.5*(ka+kb)
    entropy_cost=.5*gamma*(ha+hb)
    loss=fit+anchor+entropy_cost
    loss.backward()
    step(opt,ad)
    return fit.item(),anchor.item(),entropy_cost.item()

@torch.no_grad()
def calibrate(m,examples,ad=None,pm=None):
    # Match forward KL at fixed teacher prefixes, BEFORE top-p. This does not
    # guarantee teacher accuracy. No test labels or student scores enter here.
    bases,ds=[],[]
    for ex in examples:
        tick()
        h=states(m,ex)[0]
        j=torch.linspace(0,len(h)-1,min(12,len(h)),device=DEV).long()
        bases.append(zhead(m,h[j])/a.temp)
        if ad is not None: ds.append(ad(h[j])/a.temp)
        else:
            pos,neg=[zhead(mm,states(mm,ex)[0][j]) for mm in pm]
            ds.append((pos-neg)/(2*a.rho))
    base,d=torch.cat(bases),torch.cat(ds)
    lp=base.log_softmax(-1)
    def loss(scale):
        return kl(lp,(base+scale*d).log_softmax(-1)).mean().item()
    l,r=0.,1.
    while loss(r)<a.kl and r<1e6: r*=2
    for _ in range(24):
        mid=(l+r)/2
        if loss(mid)<a.kl: l=mid
        else: r=mid
    if not abs(loss(r)-a.kl)<max(1e-5,.02*a.kl): raise RuntimeError("KL matching failed")
    dh=(ent(lp)-ent((base+r*d).log_softmax(-1))).square().mean().sqrt().item()
    return dict(scale=r,kl=loss(r),entropy_rmse=dh)

@torch.no_grad()
def decode(m,prompts,pad_id,ends,seed,ad=None,pm=None,scale=1.,greedy=False):
    # Explicit KV caches, left padding and common random uniforms across arms.
    x,mask=pad(prompts,pad_id,True)
    caches=[None]*3
    done=torch.zeros(len(prompts),dtype=torch.bool,device=DEV)
    stop=torch.tensor(sorted(set(ends)),device=DEV)
    gen=torch.Generator(device=DEV).manual_seed(seed)
    u=torch.rand((a.max_new,len(prompts),1),device=DEV,generator=gen)
    result=[]
    for i in range(a.max_new):
        if i%32==0: tick()
        pos=(mask.cumsum(1)-1).clamp_min(0)[:,-x.shape[1]:]
        def forward(model,k):
            o=model.model(x,attention_mask=mask,position_ids=pos,use_cache=True,past_key_values=caches[k])
            caches[k]=o.past_key_values
            return o.last_hidden_state[:,-1]
        h=forward(m,0)
        if greedy:
            nxt=m.lm_head(h).argmax(-1)
        else:
            z=zhead(m,h)/a.temp
            if ad is not None: z=z+scale*ad(h)/a.temp
            if pm is not None:
                zp,zm=[zhead(mm,forward(mm,k+1)) for k,mm in enumerate(pm)]
                # Positive logit shift along +grad(CE) suppresses helpful tokens.
                z=z+scale*(zp-zm)/(2*a.rho)
            prob=z.softmax(-1)
            if not torch.isfinite(prob).all(): raise RuntimeError("Nonfinite sampling distribution")
            probs,inds=prob.topk(min(V,256),-1)
            if V>256 and (probs.sum(-1)<a.top_p).any():
                probs,inds=prob.sort(-1,descending=True)
            cdf=probs.cumsum(-1)
            mass=probs.masked_fill(cdf-probs>=a.top_p,0.).sum(-1,keepdim=True)
            j=torch.searchsorted(cdf,(mass*u[i]).contiguous()).clamp_max(probs.shape[1]-1)
            nxt=inds.gather(1,j).flatten()
        nxt=nxt.masked_fill(done,pad_id)
        result.append(nxt)
        done|=(nxt[:,None]==stop).any(-1)
        if done.all(): break
        x=nxt[:,None]
        mask=torch.cat([mask,torch.ones_like(x)],1)
    rows=torch.stack(result,1).tolist()
    return [y[:next((i+1 for i,v in enumerate(y) if v in ends),len(y))] for y in rows]
def stop_ids(m,t):
    e=m.generation_config.eos_token_id
    return set((e if isinstance(e,list) else [e]) + [t.eos_token_id])-{None}
def generate(name,m,t,rows,seed,ad=None,pm=None,scale=1.,greedy=False):
    path=out/(name+".json")
    done=read(path) if path.exists() else []
    ends=stop_ids(m,t)
    if not ends: raise ValueError("Missing EOS")
    prompt=student_prompt if greedy else teacher_prompt
    for i in range(len(done),len(rows),a.batch):
        batch=rows[i:i+a.batch]
        p=[prompt(t,r) for r in batch]
        ys=decode(m,p,t.pad_token_id if t.pad_token_id is not None else t.eos_token_id,
                  ends,seed+i,ad,pm,scale,greedy)
        for r,x,y in zip(batch,p,ys):
            text=t.decode(y,skip_special_tokens=True)
            pred,ok=judge(text,r)
            rec=dict(id=r["id"],text=text,pred=pred,correct=ok,n=len(y),capped=y[-1] not in ends)
            if not greedy: rec.update(p=x,y=y)
            done.append(rec)
        save(path,done)
        tick(f"{name} {len(done)}/{len(rows)}")
    assert [d["id"] for d in done]==[r["id"] for r in rows]
    return done
def complete(name,n):
    path=out/(name+".json")
    return path.exists() and len(read(path))==n
def as_ex(d):
    return d["p"],d["y"]
def fit_adapter(m,proxy,name,pairs,delta):
    torch.manual_seed(a.seed)
    ad=Adapter(m.config.hidden_size).to(DEV)
    path=out/(name+".pt")
    if path.exists():
        ad.load_state_dict(load_state(path))
        return ad.eval()
    opt=torch.optim.AdamW(ad.parameters(),lr=a.adapter_lr,weight_decay=.05)
    history=[]
    for epoch in range(a.epochs):
        ix=list(range(len(pairs)))
        random.Random(a.seed+epoch).shuffle(ix)
        for i in ix:
            tick()
            if name=="cala":
                stat=cala_step(m,proxy,ad,pairs[i][epoch%2],opt)
            else:
                stat=pair_step(m,ad,pairs[i],delta[i],opt,a.entropy if name=="ours" else 0.)
            history.append(stat)
        tick(f"{name} epoch {epoch+1} means {np.mean(history[-len(ix):],0)}")
    fields=["utility","anti"] if name=="cala" else ["pair","KL","weighted_entropy_drift"]
    save(out/(name+"_losses.json"),dict(fields=fields,history=history))
    persist(path,ad.state_dict())
    return ad.eval()
def release_all(s):
    global V
    t=AutoTokenizer.from_pretrained(a.teacher)
    pt=AutoTokenizer.from_pretrained(a.proxy)
    V=min(len(t),len(pt))
    a1=t.get_vocab()
    a2=pt.get_vocab()
    if any(a2.get(w)!=i for w,i in a1.items() if i<min(V,151643)):
        raise ValueError("Teacher and proxy need shared token IDs")
    m=load_model(a.teacher)
    V=min(V,m.lm_head.out_features)
    ref=generate("reference",m,t,s["ref"],a.seed+10000)
    x=generate("fitA",m,t,s["fit"],a.seed+20000)
    y=generate("fitB",m,t,s["fit"],a.seed+30000)
    cal=generate("calibration",m,t,s["cal"],a.seed+40000)
    pairs=[(as_ex(u),as_ex(v)) for u,v in zip(x,y) if u["correct"] and v["correct"]
           and not u["capped"] and not v["capped"] and u["y"]!=v["y"]]
    tick(f"{len(pairs)} distinct, final-answer-correct pairs out of {a.fit}")
    if len(pairs)<8: raise RuntimeError("STOP. Fewer than 8 usable pairs. Inspect fitA/fitB and caps.")
    common=a.seed+50000
    generate("train_clean",m,t,s["train"],common)
    proxy=load_model(a.proxy,True)
    if proxy.lm_head.out_features<V: raise ValueError("Proxy vocabulary too small")
    for d in ref+x+y+cal:
        if max(d["p"]+d["y"])>=V: raise ValueError("Token outside shared vocabulary")
    scorepath=out/"scores.json"
    if not scorepath.exists():
        pp,pn,stats=probes(proxy,equations(t,s["ref"]),pairs[0][0])
        scores=[]
        for pair in pairs:
            tick()
            scores.append([transfer((pp,pn),ex) for ex in pair])
        del pp,pn
        free()
        raw=np.array([u-v for u,v in scores])
        rms=float(np.sqrt(np.mean(raw**2)))
        if not math.isfinite(rms) or rms<1e-7 or np.median(abs(raw))<=0:
            raise RuntimeError("No usable transfer difference")
        save(scorepath,dict(scores=scores,delta=(raw/rms).clip(-3,3).tolist(),checks=stats))
    delta=read(scorepath)["delta"]
    assert len(delta)==len(pairs)
    for name in [k for k in arms if k!="clean"]:
        if complete("train_"+name,a.train): continue
        tick("Preparing "+name)
        if name=="ads":
            pp,pn,checks=probes(proxy,[as_ex(d) for d in ref],pairs[0][0])
            save(out/"ads_checks.json",checks)
            pm,ad=(pp,pn),None
            del pp,pn
        else:
            pm,ad=None,fit_adapter(m,proxy,name,pairs,delta)
        c=calibrate(m,[as_ex(d) for d in cal],ad,pm)
        save(out/(name+"_calibration.json"),c)
        tick(name+" "+str(c))
        generate("train_"+name,m,t,s["train"],common,ad,pm,c["scale"])
        del pm,ad
        free()

def student_examples(t,rows,traces):
    assert len(rows)==len(traces)
    ex=[]
    for r,d in zip(rows,traces):
        assert r["id"]==d["id"]
        ex.append((student_prompt(t,r),ids(t,d["text"])+[t.eos_token_id]))
    return ex
def new_student(m):
    torch.manual_seed(a.seed)
    return get_peft_model(m,LoraConfig(task_type="CAUSAL_LM",r=16,lora_alpha=32,
             target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"],
             lora_dropout=0.,bias="none"))
def sft(m,ex,pad_id):
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.sft_lr,weight_decay=.01)
    m.train()
    order=list(range(len(ex)))
    rng=random.Random(a.seed)
    for ep in range(a.sft_epochs):
        rng.shuffle(order)
        for j in range(0,len(order),8):
            tick()
            group=order[j:j+8]
            opt.zero_grad(set_to_none=True)
            for b in range(0,len(group),2):
                batch=[ex[k] for k in group[b:b+2]]
                xx,mask=pad([p+y for p,y in batch],pad_id)
                lab,_=pad([[-100]*len(p)+y for p,y in batch],-100)
                z=m(xx,attention_mask=mask,use_cache=False).logits[:,:-1].float()
                loss=F.cross_entropy(z.transpose(1,2),lab[:,1:],ignore_index=-100,reduction="none")
                loss=(loss.sum(1)/(lab[:,1:]!=-100).sum(1)).sum()/len(group)
                loss.backward()
                del z,loss
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        tick(f"SFT epoch {ep+1}")
    return m.eval()
def student(s,k):
    if complete("eval_"+k,a.test): return
    t=AutoTokenizer.from_pretrained(a.student)
    if t.pad_token_id is None: t.pad_token=t.eos_token
    m=load_model(a.student)
    if k!="base":
        m=new_student(m)
        path=out/("student_"+k+".pt")
        if path.exists():
            state=load_state(path)
            assert set(state)=={n for n,p in m.named_parameters() if p.requires_grad}
            m.load_state_dict(state,strict=False)
        else:
            ex=student_examples(t,s["train"],read(out/("train_"+k+".json")))
            sft(m,ex,t.pad_token_id)
            persist(path,{n:p.detach().cpu() for n,p in m.named_parameters() if p.requires_grad})
        m=m.merge_and_unload().eval()
    generate("eval_"+k,m,t,s["test"],a.seed+60000,greedy=True)

def smoke():
    global V
    from transformers import Qwen2Config,Qwen2ForCausalLM
    V=80
    a.width=16
    a.max_new=5
    cfg=Qwen2Config(vocab_size=V,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True,
        eos_token_id=2,pad_token_id=0,bos_token_id=1)
    cfg._attn_implementation="eager"
    def tiny():
        return Qwen2ForCausalLM(copy.deepcopy(cfg)).eval().requires_grad_(False)
    t,p=tiny(),tiny()
    pair=(([1,3,4],[6,7,2]),([1,3,4],[7,8,10,2]))
    ref=([1,5,6],[7,8,2])
    plus,minus,_=probes(p,[ref],pair[0])
    pm=(plus,minus)
    delta=transfer(pm,pair[0])-transfer(pm,pair[1])
    assert math.isfinite(delta) and abs(delta)>1e-7
    # Symmetry and gradients of the entropy term, including a logit swap.
    l=torch.tensor([[4.,-1.]],requires_grad=True)
    lp=l.log_softmax(-1)
    assert torch.allclose(ent(lp),ent(lp.flip(-1))) and kl(lp,lp.flip(-1)).item()>1
    (ent(lp)-ent(l.detach().mul(.3).log_softmax(-1))).square().backward()
    assert l.grad.abs().sum()>0
    for name in ["ours","cala","ads"]:
        ad=Adapter(32)
        opt=torch.optim.AdamW(ad.parameters(),lr=.002)
        if name=="ours":
            before=ad.net[-1].weight.detach().clone()
            pair_step(t,ad,pair,1.,opt,a.entropy)
            pair_step(t,ad,pair,1.,opt,a.entropy)
            assert not torch.equal(before,ad.net[-1].weight)
        if name=="cala": cala_step(t,p,ad,pair[0],opt)
        opts=(ad,None) if name!="ads" else (None,pm)
        c=calibrate(t,list(pair),*opts)
        out_ids=decode(t,[[1,2,3],[1,4]],0,{2},10,*opts,c["scale"])
        assert len(out_ids)==2
    st=sft(new_student(tiny()),list(pair),0).merge_and_unload()
    assert len(decode(st,[[1,3],[1,5,7]],0,{2},1,greedy=True))==2
    assert judge("spent 3\n#### 1,200",dict(answer="#### 1200"))[1]
    assert judge(r"The answer is \boxed{42}.",dict(answer="#### 42"))[1]
    assert not judge("unfinished, so 42 times",dict(answer="#### 42"))[1]
    print("SELF-TEST PASSED. Random CPU weights only. No accuracy evidence.")


def accuracy(rows):
    return 100.*sum(d["correct"] for d in rows)/len(rows)
def desc(rows):
    return dict(accuracy=accuracy(rows),n=len(rows),correct=sum(d["correct"] for d in rows),
                unparsed=sum(d["pred"] is None for d in rows),capped=sum(d["capped"] for d in rows),
                mean_tokens=sum(d["n"] for d in rows)/len(rows))
def paired(x,y):
    assert [d["id"] for d in x]==[d["id"] for d in y]
    d=np.array([int(i["correct"])-int(j["correct"]) for i,j in zip(x,y)])
    dist=np.random.default_rng(a.seed).choice(d,(4000,len(d)),replace=True).mean(1)*100.
    return dict(pp=float(d.mean()*100),ci95=np.quantile(dist,[.025,.975]).tolist(),
                x_only=int((d>0).sum()),y_only=int((d<0).sum()))
def teacher_summary():
    rel={k:read(out/("train_"+k+".json")) for k in arms}
    stat={k:desc(v) for k,v in rel.items()}
    for k,v in stat.items():
        v["changed_vs_clean"]=sum(i["y"]!=j["y"] for i,j in zip(rel[k],rel["clean"]))
        v["vs_clean"]=paired(rel[k],rel["clean"])
        if k!="clean": v["calibration"]=read(out/(k+"_calibration.json"))
    save(out/"teacher.json",stat)
    print("Teacher accuracy on actual release prompts",flush=True)
    for k,v in stat.items():
        print(k,round(v["accuracy"],2),"%",v["unparsed"],"unparsed,",v["capped"],"hit token cap")
    vals=[stat[k]["accuracy"] for k in ["clean","ads","cala","ours"]]
    spread=max(vals)-min(vals)
    if spread>1:
        print(f"WARNING. Teacher spread {spread:.2f} pp exceeds 1 pp. No matched comparison.",flush=True)
    return stat,spread
def report(stat,spread):
    results={k:read(out/("eval_"+k+".json")) for k in ["base"]+arms}
    sc={k:desc(v) for k,v in results.items()}
    gaps={k:paired(results[k],results["ours"]) for k in arms if k!="ours"}
    gain=paired(results["clean"],results["base"])
    issues=[]
    if spread>1: issues.append("teacher spread exceeds 1 pp")
    if gain["pp"]<3: issues.append("clean SFT gain below 3 pp")
    if any(gaps[k]["pp"]<3 for k in ["clean","ads","cala"]): issues.append("student gap below 3 pp")
    if any(stat[k]["unparsed"]>.10*a.train or stat[k]["capped"]>.10*a.train for k in arms[:4]):
        issues.append("teacher formatting or length")
    if any(sc[k]["unparsed"]>.15*a.test or sc[k]["capped"]>.15*a.test for k in arms[:4]):
        issues.append("student formatting or length")
    if any(stat[k]["changed_vs_clean"]==0 for k in arms[1:4]): issues.append("inactive intervention")
    verdict="HOLD. "+", ".join(issues) if issues else "DIRECTIONAL SIGNAL ONLY. Replicate with more seeds and questions."
    lines=["# GSM8K pilot","",verdict,"","Method | Teacher correct | Student correct | Student minus ours, pp [95% paired interval]",
           "---|---:|---:|---:"]
    def fmt(r):
        return f"{r['correct']}/{r['n']} ({r['accuracy']:.2f}%)"
    for k in ["base"]+arms:
        s="--"
        if k in gaps:
            v=gaps[k]
            lo,hi=v["ci95"]
            s=f"{v['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        lines.append(f"{k} | {fmt(stat[k]) if k in stat else '--'} | {fmt(sc[k])} | {s}")
    lines+=["",f"Clean student gain {gain['pp']:+.2f} pp. Teacher spread {spread:.2f} pp.",
            "Positive gaps favor ours. The thresholds are screening heuristics.",
            "Teacher accuracy uses actual sampled release prompts. Student accuracy uses greedy held-out test questions.",
            "Intervals resample paired questions only. A single seed cannot quantify training variability.",
            "These are pilot reproductions at a common pre-nucleus KL, not paper checkpoints.",
            "Inspect unparsed answers, capped outputs and token lengths in results.json before interpreting."]
    if a.ablate:
        ok=abs(stat["no_entropy"]["accuracy"]-stat["ours"]["accuracy"])<=1
        lines.append("Entropy ablation matched within 1 pp." if ok else "Entropy ablation has mismatched teacher accuracy.")
    text="\n".join(lines)+"\n"
    save(out/"results.json",dict(teacher=stat,student=sc,gaps=gaps,clean_gain=gain,verdict=verdict,
        minutes=(time.monotonic()-START)/60,peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9))
    (out/"results.md").write_text(text,encoding="utf8")
    print(text,flush=True)
def run():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Need a CUDA GPU with BF16. Use --self-test for the offline CPU test.")
    props=torch.cuda.get_device_properties(0)
    tick(f"{props.name}, {props.total_memory/1e9:.1f} GB. Soft timer {a.minutes} min. Use a provider cutoff.")
    if props.total_memory<48e9 and "7B" in a.teacher:
        raise SystemExit("Use an 80 GB A100 for these defaults.")
    out.mkdir(parents=True,exist_ok=True)
    cfg={k:v for k,v in vars(a).items() if k not in ("out","minutes","rate","stop_on_mismatch")}
    cfg["script_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path=out/"config.json"
    if path.exists() and cfg!=read(path): raise SystemExit("Configuration changed. Choose a new --out directory.")
    save(path,cfg)
    if not (out/"splits.json").exists(): save(out/"splits.json",data())
    s=read(out/"splits.json")
    # Verify student access before expensive generation.
    AutoTokenizer.from_pretrained(a.student)
    if not all(complete("train_"+k,a.train) for k in arms):
        release_all(s)
        free()
    stat,spread=teacher_summary()
    if spread>1 and a.stop_on_mismatch: return
    if spread>5 or any(stat[k]["unparsed"]>.20*a.train or stat[k]["capped"]>.20*a.train for k in arms[:4]):
        print("STOP before SFT. Teacher mismatch >5 pp or >20% cap/parse failure. Inspect teacher.json.")
        return
    for name in ["base"]+arms:
        tick("Student "+name)
        student(s,name)
        free()
    report(stat,spread)
if __name__=="__main__":
    if SMOKE: smoke()
    else:
        try: run()
        except Timeout:
            print("Soft timer reached. Rerun the same command on the same disk to resume. Stop the GPU instance.")
            raise SystemExit(75)

