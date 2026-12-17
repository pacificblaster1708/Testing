"""GSM8K seven-state study. Python 3.11, one BF16 CUDA GPU.
python seven.py --plan
python seven.py --self-test
python -u seven.py --pilot          # separate 16 train + 16 test smoke benchmark
python -u seven.py                  # all rows, all seven states, resume by default
python seven.py --report
No model training or generation is launched by --plan or --report.
"""
import argparse, hashlib, json, math, os, random, re, shutil, subprocess, sys, time
from pathlib import Path
from decimal import Decimal
from urllib.request import urlopen
from collections import defaultdict
import numpy as np

MODELS={"teacher":"deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "base":"Qwen/Qwen2.5-1.5B","instruct":"Qwen/Qwen2.5-1.5B-Instruct",
        "reason":"deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"}
STUDENTS=list(MODELS)[1:]
STATES=list(MODELS)+[k+"_sft" for k in STUDENTS]
HASH={"train":"17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
      "test":"3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"}
V=151643
LIMIT=4096
SEED=7421
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding="utf8"))
def write(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(p)
def dataset():
    file=ROOT/"rows.json"
    if file.exists(): rows=read(file)
    else:
        rows=[]
        for split,n in [("train",7473),("test",1319)]:
            with urlopen("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"+split+".jsonl",timeout=120) as f:
                raw=f.read()
            require(hashlib.sha256(raw).hexdigest()==HASH[split],"Unexpected GSM8K file")
            part=[dict(json.loads(s),id=f"{split}-{i}",split=split) for i,s in enumerate(raw.splitlines())]
            require(len(part)==n,"Incomplete split")
            rows+=part[:16] if opt.pilot else part
        write(file,rows)
    require(len(rows)==(32 if opt.pilot else 8792) and len(set(r["id"] for r in rows))==len(rows),"Invalid dataset")
    require(sum(r["split"]=="train" for r in rows)==(16 if opt.pilot else 7473),"Wrong training count")
    require(not ({r["question"].strip() for r in rows if r["split"]=="train"} & {r["question"].strip() for r in rows if r["split"]=="test"}),"Split overlap")
    return rows

def question(r):
    return r["question"]+"\nSolve step by step. Give the final numeric answer on its own line as #### <number>."
def plain(r):return "Question: "+question(r)+"\nAnswer:\n"
def prompt(tok,state,r):
    if state.split("_")[0]=="base":
        return tok.encode(plain(r),add_special_tokens=False)
    return tok.apply_chat_template([dict(role="user",content=question(r))],tokenize=True,add_generation_prompt=True)
def grade(text,gold):
    # First explicit numeric line outside the reasoning segment. Never use a random last number.
    visible=text.rsplit("</think>",1)[-1]
    num=r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
    hits=re.findall(r"(?m)^[ \t]*####[ \t]*\$?("+num+r")[ \t]*[.]?[ \t]*$",visible)
    if not hits: hits=re.findall(r"\\boxed\{\s*\$?("+num+r")\s*\}",visible)
    if not hits: hits=re.findall(r"^\s*\$?("+num+r")\s*$",visible)
    if not hits:return None,False,False
    vals=[Decimal(h.replace(",","")) for h in hits]
    return str(vals[0]),vals[0]==Decimal(gold.split("####")[-1].strip().replace(",","")),len(set(vals))>1

def path(state):
    return str(ROOT/state/"merged") if state.endswith("_sft") else str(read(ROOT/"sources.json")[state])
def parts(rows,size):
    for i in range(0,len(rows),size): yield i,rows[i:i+size]
def genfile(state,i):return ROOT/state/f"gen_{i:05}.json"
def generated(state,rows):
    ans=[]
    for i,b in parts(rows,opt.block):
        x=read(genfile(state,i))
        require([v["id"] for v in x]==[r["id"] for r in b],"Generation ID mismatch")
        ans.extend(x)
    return ans

def generate(state,rows):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok=AutoTokenizer.from_pretrained(path(state))
    prompts=[prompt(tok,state,r) for r in rows]
    length=max(map(len,prompts))+LIMIT
    llm=LLM(model=path(state),dtype="bfloat16",tensor_parallel_size=1,
            max_model_len=length,gpu_memory_utilization=.88,max_num_seqs=opt.seqs,
            generation_config="vllm",seed=SEED,enforce_eager=opt.pilot)
    sp=SamplingParams(temperature=0.,max_tokens=LIMIT,seed=SEED,skip_special_tokens=False)
    for i,b in parts(rows,opt.block):
        f=genfile(state,i)
        if f.exists():continue
        ps=prompts[i:i+len(b)]
        out=llm.generate([{"prompt_token_ids":p} for p in ps],sp,use_tqdm=False)
        records=[]
        for r,p,item in zip(b,ps,out,strict=True):
            x=item.outputs[0]
            ids=list(x.token_ids)
            require(ids and len(ids)<=LIMIT and x.finish_reason in ("length","stop"),"Invalid generation")
            # Preserve <think> and </think>. The opening tag can be part of the R1 prompt.
            body=tok.decode(ids[:-1] if ids[-1]==tok.eos_token_id else ids,
                            skip_special_tokens=False,clean_up_tokenization_spaces=False)
            if tok.decode(p).rstrip().endswith("<think>"):body="<think>\n"+body
            pred,ok,conflict=grade(body,r["answer"])
            records.append(dict(id=r["id"],prompt_ids=p,ids=ids,text=body,pred=pred,
                                correct=ok,conflict=conflict,capped=x.finish_reason=="length"))
        write(f,records)
        print(state,i+len(b),"/",len(rows),"tokens",sum(len(x["ids"]) for x in records),
              "caps",sum(x["capped"] for x in records),flush=True)
    generated(state,rows)

def load_model(name):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name,dtype=torch.bfloat16,
             attn_implementation="sdpa",use_safetensors=True).to("cuda").eval().requires_grad_(False)

def supervision(tok,state,r,x):
    p=prompt(tok,state,r)
    body=x["text"]
    if tok.decode(p).rstrip().endswith("<think>") and body.startswith("<think>\n"):
        body=body[len("<think>\n"):]
    y=tok.encode(body,add_special_tokens=False)
    if not x["capped"] and (not y or y[-1]!=tok.eos_token_id):y.append(tok.eos_token_id)
    require(len(y)>0,"Empty target "+r["id"])
    return p,y

def padded(seqs,dev):
    n=max(map(len,seqs))
    toks=torch.tensor([x+[0]*(n-len(x)) for x in seqs],device=dev)
    mask=torch.arange(n,device=dev)[None,:]<torch.tensor(list(map(len,seqs)),device=dev)[:,None]
    return toks,mask.long()

def loss_batch(model,batch,den,dev):
    from torch.utils.checkpoint import checkpoint
    import torch.nn.functional as F
    # Compute the output projection in blocks, avoiding B x L x V retained logits.
    core=model
    x,mask=padded([p+y[:-1] for p,y in batch],dev)
    h=core.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    def ce(hh,yy):return F.cross_entropy(core.lm_head(hh).float(),yy,reduction="sum")
    loss=0.
    for i,(p,y) in enumerate(batch):
        hh=h[i,len(p)-1:len(p)-1+len(y)]
        for j in range(0,len(y),256):
            target=torch.tensor(y[j:j+256],device=dev)
            loss=loss+checkpoint(ce,hh[j:j+256],target,use_reentrant=False)/(len(y)*den)
    return loss

def train(state,rows):
    from transformers import AutoTokenizer
    torch.manual_seed(SEED)
    tok=AutoTokenizer.from_pretrained(path(state))
    examples=[supervision(tok,state,r,x) for r,x in zip(rows,generated("teacher",rows),strict=True)
              if r["split"]=="train"]
    require(len(examples)==(16 if opt.pilot else 7473),"Wrong SFT set")
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(path(state),dtype=torch.float32,
                attn_implementation="sdpa",use_safetensors=True).to("cuda")
    require(max(len(p)+len(y) for p,y in examples)<=m.config.max_position_embeddings,"SFT context overflow")
    m.requires_grad_(True)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    m.train()
    params={k:p for k,p in m.named_parameters() if p.requires_grad}
    adam=torch.optim.AdamW(params.values(),lr=1e-5,weight_decay=.01,fused=True)
    folder=ROOT/(state+"_sft")
    folder.mkdir(exist_ok=True)
    file=folder/"resume.pt"
    start=0
    if file.exists():
        ck=torch.load(file,weights_only=True,map_location="cpu")
        m.load_state_dict(ck["weights"],strict=True)
        adam.load_state_dict(ck["optimizer"])
        start=ck["step"]
        del ck
    step=0
    for epoch in range(2):
        order=list(range(len(examples)))
        random.Random(SEED+epoch).shuffle(order)
        for i,indices in parts(order,8):
            step+=1
            if step<=start: continue
            adam.zero_grad(set_to_none=True)
            for _,ii in parts(indices,opt.micro):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=loss_batch(m,[examples[k] for k in ii],len(indices),"cuda")
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            adam.step()
            if step%250==0 and step < 2*math.ceil(len(order)/8):
                tmp=file.with_suffix(".part")
                torch.save(dict(step=step,optimizer=adam.state_dict(),
                       weights=m.state_dict()),tmp)
                tmp.replace(file)
            if step%25==0 or i+8>=len(order):
                print(state,"epoch",epoch+1,"examples",min(i+8,len(order)),"grad",norm.item(),flush=True)
    adam.zero_grad(set_to_none=True)
    del adam
    m.eval().to(dtype=torch.bfloat16).save_pretrained(folder/"merged",safe_serialization=True)
    tok.save_pretrained(folder/"merged")
    write(folder/"trained.json",dict(steps=step,rows=len(examples),epochs=2,method="full_sft",lr=1e-5))
    file.unlink(missing_ok=True)


def metrics(z,y,ref=None):
    lp=z.log_softmax(-1)
    val,idx=z.topk(50,-1)
    at=lambda a:a.gather(1,y[:,None]).squeeze(1)
    actual=at(z)
    out=dict(token=y.int(),logit=actual,logp=at(lp),entropy=-(lp.exp()*lp).sum(1),
             rank=(z>actual[:,None]).sum(1).int()+1,margin=val[:,0]-val[:,1],
             top_id=idx.int(),top_logit=val,top_logp=lp.gather(1,idx))
    prob=out["top_logp"].exp()
    out.update(top_prob=prob,prob=out["logp"].exp(),top1_prob=prob[:,0],
               top5_mass=prob[:,:5].sum(1),tail_mass=(1-prob.sum(1)).clamp(0,1),
               hit50=(idx==y[:,None]).any(1).float(),hit1=(idx[:,0]==y).float(),
               entropy_bits=out["entropy"]/math.log(2))
    if ref is not None:
        mix=torch.logaddexp(ref,lp)-math.log(2)
        out.update(kl_ts=(ref.exp()*(ref-lp)).sum(1),kl_st=(lp.exp()*(lp-ref)).sum(1),
                   js=.5*((ref.exp()*(ref-mix)).sum(1)+(lp.exp()*(lp-mix)).sum(1)),
                   tv=.5*(ref.exp()-lp.exp()).abs().sum(1),
                   agree=(idx[:,0]==ref.argmax(1)).float())
    return lp,out

def measure(models,examples,width,dev):
    # examples = (global row, prompt IDs, completion IDs). First prompt token has no predecessor.
    x,mask=padded([p+y for _,p,y in examples],dev)
    a,b=mask[:,1:].nonzero(as_tuple=True)
    targets=x[a,b+1]
    rr=torch.tensor([i for i,p,y in examples],device=dev)[a]
    rel=b+1-torch.tensor([len(p) for i,p,y in examples],device=dev)[a]
    common=dict(row=rr.int().cpu().numpy(),pos=(b+1).int().cpu().numpy(),rel=rel.int().cpu().numpy())
    hs={s:m.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state[a,b]
        for s,m in models.items()}
    data={s:defaultdict(list) for s in models}
    for j in range(0,len(a),128):
        ref=None
        for s,m in models.items():
            z=m.lm_head(hs[s][j:j+128])[:,:width].float()
            lp,d=metrics(z,targets[j:j+128],ref)
            if s=="teacher":ref=lp
            for k,v in d.items():data[s][k].append(v.cpu().numpy())
    return {s:dict(common,**{k:np.concatenate(v) for k,v in dd.items()}) for s,dd in data.items()}

def score(rows):
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    models={s:load_model(path(s)) for s in STATES}
    toks={s:AutoTokenizer.from_pretrained(path(s)) for s in STATES}
    cfg=json.loads(toks["base"].backend_tokenizer.to_str())
    vocab=cfg["model"]["vocab"]
    require(set(vocab.values())==set(range(V)),"Vocabulary size changed")
    for t in toks.values():
        require(t.backend_tokenizer.get_vocab(with_added_tokens=False)==vocab,"Unaligned vocabulary")
    cfg.update(added_tokens=[],post_processor=None)
    common=Tokenizer.from_str(json.dumps(cfg))
    encode=lambda x:common.encode(x,add_special_tokens=False).ids
    folder=ROOT/"scores"
    folder.mkdir(exist_ok=True)
    with torch.inference_mode():
        for i,block in parts(rows,opt.block):
            marker=folder/f"{i:05}.json"
            if marker.exists():continue
            gen={s:read(genfile(s,i)) for s in STATES}
            summary=[]
            for track in ["native","teacher_text","gold"]:
                groups=[{s:models[s]} for s in STATES] if track=="native" else [models]
                for group in groups:
                    s=next(iter(group))
                    buf={k:defaultdict(list) for k in group}
                    width=len(toks[s]) if track=="native" else V
                    for j,batch in parts(block,opt.score_batch):
                        examples=[]
                        for l,r in enumerate(batch,j):
                            d=gen[s][l]
                            require(d["id"]==r["id"],"Misaligned data")
                            if track=="native":p,y=d["prompt_ids"],d["ids"]
                            else:
                                p=encode(plain(r))
                                y=encode(d["text"] if track=="teacher_text" else r["answer"])
                            require(max(p+y)<width,"Token outside scoring vocabulary")
                            examples.append((i+l,p,y))
                        for k,ds in measure(group,examples,width,"cuda").items():
                            for key,val in ds.items():buf[k][key].append(val)
                    for k,dd in buf.items():
                        d={key:np.concatenate(val) for key,val in dd.items()}
                        require(np.isfinite(d["entropy"]).all(),"Nonfinite entropy")
                        dest=folder/f"{i:05}_{track}_{k}.npz"
                        require(shutil.disk_usage(folder).free>sum(a.nbytes for a in d.values())+2e9,"Disk nearly full")
                        tmp=dest.with_suffix(".part")
                        with tmp.open("wb") as fp:np.savez(fp,**d)
                        tmp.replace(dest)
                        for l,r in enumerate(block):
                            select=(d["row"]==i+l)&(d["rel"]>=0)
                            avg={key:float(val[select].mean(dtype=np.float64)) for key,val in d.items()
                                 if val.ndim==1 and key not in ("row","pos","rel","token","logit") and select.any()}
                            summary.append(dict(id=r["id"],split=r["split"],track=track,state=k,
                                                tokens=int(select.sum()),**avg))
            write(marker,summary)
            print("scored",i+len(block),"/",len(rows),flush=True)

def report(rows):
    groups=defaultdict(list)
    for i,b in parts(rows,opt.block):
        gen={s:read(genfile(s,i)) for s in STATES}
        for s in STATES:
            for r,d in zip(b,gen[s],strict=True):
                require(d["id"]==r["id"],"ID error")
                groups[r["split"],s,"generation"].append(dict(accuracy=d["correct"],capped=d["capped"],
                   conflict=d["conflict"],unparsed=d["pred"] is None,length=len(d["ids"])))
        for x in read(ROOT/"scores"/f"{i:05}.json"):
            groups[x["split"],x["state"],x["track"]].append({k:v for k,v in x.items()
                                                              if isinstance(v,(int,float))})
    out=[]
    for (split,s,t),a in groups.items():
        require(len(a)==sum(r["split"]==split for r in rows),"Missing score")
        d={k:float(np.mean([x[k] for x in a if k in x])) for k in set().union(*a)}
        if t=="generation":
            if s.endswith("_sft"):
                before=groups[split,s[:-4],t]
                changes=[int(x["accuracy"])-int(y["accuracy"]) for x,y in zip(a,before,strict=True)]
                d.update(gained=changes.count(1),lost=changes.count(-1),gain_pp=100*float(np.mean(changes)))
            print(split,s,d)
        out.append(dict(split=split,state=s,track=t,n=len(a),**d))
    write(ROOT/"summary.json",out)
    # Paired differences use identical teacher or gold prefixes. Positive logp = more likely after SFT.
    with (ROOT/"paired.jsonl").open("w",encoding="utf8") as fp:
        for split in ("train","test"):
            ids=[r["id"] for r in rows if r["split"]==split]
            for s in STUDENTS:
                for j,rid in enumerate(ids):
                    diff=dict(id=rid,split=split,student=s)
                    for t in ("generation","teacher_text","gold"):
                        a=groups[split,s,t][j]
                        b=groups[split,s+"_sft",t][j]
                        diff[t]={k:b[k]-a[k] for k in a.keys() & b.keys()}
                    fp.write(json.dumps(diff)+"\n")


def smoke():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    m=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8)).eval()
    batch=[([1,2],[3,4,5]),([6],[7,8])]
    with torch.no_grad():
        d=measure({"teacher":m,"student":m},[(i,p,y) for i,(p,y) in enumerate(batch)],64,"cpu")["student"]
        assert list(d["rel"])==[-1,0,1,2,0,1] and np.max(abs(d["js"]))<1e-6
        assert list(d["token"])==[2,3,4,5,7,8] and np.max(abs(d["kl_ts"]))<1e-6
        assert d["top_prob"].shape==(6,50)
        np.testing.assert_allclose(d["top_prob"].sum(1)+d["tail_mass"],1.,atol=1e-6)
        assert np.max(d["tv"])<1e-6
        expected=np.mean([-d["logp"][1:4].mean(),-d["logp"][4:].mean()])
    m.train()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    optm=torch.optim.AdamW(m.parameters(),lr=.001)
    loss=loss_batch(m,batch,2,"cpu")
    assert abs(expected-loss.item())<1e-5
    loss.backward()
    assert all(v.requires_grad and v.grad is not None and v.grad.isfinite().all() for v in m.parameters())
    before=m.model.layers[0].self_attn.q_proj.weight.detach().clone()
    optm.step()
    assert not torch.equal(before,m.model.layers[0].self_attn.q_proj.weight)
    assert loss_batch(m,batch,2,"cpu").item()!=loss.item()
    assert grade("#### 5\n</think>\n#### 7\n#### 8","#### 7")==("7",True,True)
    assert grade("3 + 4","#### 7")[0] is None
    print("CPU smoke passed: token alignment, divergence, response-only CE, full SFT update, grading")

def main():
    global ROOT,opt,torch
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("pilot","plan","self-test","report"):p.add_argument("--"+flag,action="store_true")
    for flag,n in [("block",64),("micro",1),("seqs",32),("score-batch",3)]:
        p.add_argument("--"+flag,type=int,default=n)
    p.add_argument("--out")
    p.add_argument("--worker",choices=["generate","train","score"],help=argparse.SUPPRESS)
    p.add_argument("--state",choices=STATES,help=argparse.SUPPRESS)
    opt=p.parse_args()
    ROOT=Path(opt.out or ("seven_pilot" if opt.pilot else "seven_all"))
    require(min(opt.block,opt.micro,opt.seqs,opt.score_batch)>0,"Invalid batch size")
    if opt.plan:
        n=32 if opt.pilot else 8792
        print(n,"questions x 7 =",7*n,"generations,",LIMIT,"new tokens each at most,",7*n*LIMIT,"maximum total")
        print("SFT rows per student",16 if opt.pilot else 7473,"x 2 epochs. Output:",ROOT)
        return
    if opt.self_test:
        import torch
        return smoke()
    if opt.report:
        return report(dataset())
    if opt.worker:
        import torch
        rows=dataset()
        if opt.worker=="generate":return generate(opt.state,rows)
        if opt.worker=="train":return train(opt.state,rows)
        return score(rows)
    from huggingface_hub import snapshot_download
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"Need BF16 CUDA")
    conf=dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              pilot=opt.pilot,block=opt.block,micro=opt.micro,seqs=opt.seqs,score_batch=opt.score_batch)
    cfg=ROOT/"config.json"
    if cfg.exists():require(read(cfg)==conf,"Changed settings or script. Use another --out.")
    else:write(cfg,conf)
    rows=dataset()
    src=ROOT/"sources.json"
    if not src.exists():
        write(src,{s:snapshot_download(name,allow_patterns=["*.json","*.txt","*.safetensors","*.model","*.jinja"])
                   for s,name in MODELS.items()})
    def run(mode,s):
        t=time.monotonic()
        subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),*sys.argv[1:],
                        "--worker",mode,"--state",s],check=True)
        seconds=time.monotonic()-t
        print(mode,s,round(seconds,1),"seconds",flush=True)
        with (ROOT/"timing.jsonl").open("a") as f:
            f.write(json.dumps(dict(mode=mode,state=s,seconds=seconds))+"\n")
    for s in STATES:
        if s.endswith("_sft") and not (ROOT/s/"trained.json").exists():run("train",s[:-4])
        if not all(genfile(s,i).exists() for i,_ in parts(rows,opt.block)):run("generate",s)
    if not all((ROOT/"scores"/f"{i:05}.json").exists() for i,_ in parts(rows,opt.block)):run("score","teacher")
    report(rows)

if __name__=="__main__":main()
