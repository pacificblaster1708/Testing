"""Teacher/student inference, aligned predictions and analysis. No training.
Python 3.10+, PyTorch 2.8, transformers==4.56.2, numpy.
python token_probe.py --self-test
python token_probe.py --dataset audit.zip --limit 8 --out check
python token_probe.py --dataset gsm8k --out gsm
python token_probe.py --out gsm --analyze
python token_probe.py --out gsm --inspect 0
Custom JSONL accepts prompt, question, or text. Specify --field to use another key.
No context is silently truncated. --full additionally writes all shared-vocabulary
logits and log probabilities in FP32. Demo inspection uses the summary arrays.
"""
import argparse, hashlib, json, math, os, shutil, time, urllib.request, zipfile
from collections import Counter
from pathlib import Path
import numpy as np

def options():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    for name,default in dict(dataset="gsm8k",split="both",field="",teacher="Qwen/Qwen2.5-7B-Instruct",
                             student="Qwen/Qwen2.5-0.5B",out="token_run").items():
        p.add_argument("--"+name,default=default)
    for name,d in dict(limit=0,batch=8,top=20,max_new=320,offset=0,inspect=-1).items():
        p.add_argument("--"+name.replace("_","-"),default=d,type=int)
    p.add_argument("--reference",action="store_true",help="Also score the unchanged reference answer field.")
    p.add_argument("--answer-field",default="answer")
    for key in ("full","self-test","analyze","plan","answers-only","raw-prompt"):
        p.add_argument("--"+key,action="store_true")
    a=p.parse_args()
    if min(a.batch,a.top,a.max_new)<1 or min(a.limit,a.offset)<0: p.error("Invalid size")
    return a

def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def rows(a):
    source=Path(a.dataset)
    if a.dataset=="gsm8k":
        if a.split not in ("train","test","both"): raise ValueError("Use train, test or both")
        for split in ("train","test") if a.split=="both" else [a.split]:
            url="https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"+split+".jsonl"
            with urllib.request.urlopen(url,timeout=90) as f:
                for i,line in enumerate(f):
                    if line.strip(): yield dict(json.loads(line),id=f"{split}-{i}",split=split)
    elif source.suffix==".zip":
        with zipfile.ZipFile(source) as z:
            splits=json.loads(z.read("splits.json"))
            for k in (["test"] if a.split=="both" else [a.split]):
                for r in splits[k]: yield dict(r,split=k)
    else:
        with source.open(encoding="utf-8-sig") as f:
            for i,line in enumerate(f):
                if line.strip():
                    r=json.loads(line)
                    if a.split=="both" or r.get("split")==a.split:
                        yield dict(r,id=r.get("id",i))

def prompts(a):
    import itertools
    result=[]
    for i,r in enumerate(itertools.islice(rows(a),a.offset,a.offset+a.limit if a.limit else None),a.offset):
        field=a.field or next((k for k in ("prompt","question","text") if k in r),None)
        if field is None or not isinstance(r[field],str) or not r[field].strip():
            raise ValueError(f"Missing prompt text in row {i}. Set --field.")
        text=r[field]
        if not a.raw_prompt and field=="question" and (a.dataset=="gsm8k" or a.dataset.endswith(".zip")):
            text="Question: "+text+"\nSolve briefly with the calculations. End with a separate line: #### <number>\nAnswer:\n"
        result.append(dict(index=i,id=r["id"],split=r.get("split","data"),prompt=text))
        if a.reference:
            ans=r.get(a.answer_field)
            if not isinstance(ans,str) or not ans: raise ValueError(f"Missing text reference for row {i}")
            result[-1]["reference"]=ans
    if not result: raise ValueError("No rows selected")
    return result

def stats(t,s,y,k):
    # Last column axis indexes the same tokens for both models. No sampling filters.
    lp=[v.float().log_softmax(-1) for v in (t,s)]
    mix=torch.logaddexp(*lp)-math.log(2.)
    ar=torch.arange(len(y),device=y.device)
    d={"token":y}
    for i,(name,z,l) in enumerate(zip(("t","s"),(t,s),lp)):
        prob=l.exp()
        v,ids=z.topk(k,-1)
        actual=z[ar,y]
        d.update({name+"_logit":actual.float(), name+"_logp":l[ar,y],
                  name+"_rank":1+(z>actual[:,None]).sum(-1),
                  name+"_entropy":-(prob*l).sum(-1),name+"_top":ids,
                  name+"_top_logit":v.float(),name+"_top_logp":l.gather(1,ids),
                  name+"_kl":(prob*(l-lp[1-i])).sum(-1)})
    d["js"]=sum((l.exp()*(l-mix)).sum(-1) for l in lp)*.5
    return d,lp

def batch_run(a,models,tok,items,seqs,vocab,stops,path):
    """One cache per model. Identical prefixes within each row, two branches per question."""
    n=len(items)
    dev=next(models[0].parameters()).device
    lengths=torch.tensor(list(map(len,seqs)),device=dev)
    size=int(lengths.max())
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids=torch.tensor([[pad]*(size-len(x))+x for x in seqs],device=dev)
    mask=(torch.arange(size,device=dev)[None,:]>=size-lengths[:,None]).long()
    ids,mask=ids.repeat(2,1),mask.repeat(2,1)
    past=[None,None]
    data=[]
    streams=[]
    if a.full:
        streams=[(path/(key+".f32")).open("wb") for key in ("logits","logp")]
    def record(z,y,ix,branch,pos):
        d,lp=stats(*z,y,a.top)
        d.update(row=ix,branch=branch,position=pos)
        if streams:
            for f,vals in zip(streams,(z,lp)):
                torch.stack(vals,dim=1).float().cpu().numpy().astype("<f4",copy=False).tofile(f)
        data.append(d)
    def project(h):
        return [m.lm_head(x)[...,:vocab].float() for m,x in zip(models,h)]
    alive=torch.ones(2*n,dtype=torch.bool,device=dev)
    end=torch.tensor(sorted(stops),device=dev)
    try:
        for step in range(a.max_new):
            pos=(mask.cumsum(-1)-1).clamp_min(0)[:,-ids.shape[1]:]
            hidden=[]
            for j,m in enumerate(models):
                out=m.model(input_ids=ids,attention_mask=mask,position_ids=pos,
                            past_key_values=past[j],use_cache=True)
                past[j]=out.past_key_values
                hidden.append(out.last_hidden_state)
            if step==0 and not a.answers_only:
                # Prompt positions are identical across the two paths. First token has no prefix.
                rr,cc=torch.where(mask[:n,1:].bool() & mask[:n,:-1].bool())
                for j in range(0,len(rr),32):
                    i,c=rr[j:j+32],cc[j:j+32]
                    record(project([h[i,c] for h in hidden]),ids[i,c+1],i,torch.zeros_like(i),pos[i,c+1])
            z=project([h[:,-1] for h in hidden])
            y=torch.cat((z[0][:n].argmax(-1),z[1][n:].argmax(-1)))
            active=alive.nonzero().flatten()
            ii=active%n
            record([v[active] for v in z],y[active],ii,1+active//n,lengths[ii]+step)
            ids=torch.where(alive,y,pad)[:,None]
            mask=torch.cat((mask,alive.long()[:,None]),-1)
            alive=alive & ~(y[:,None]==end).any(1)
            if not alive.any(): break
        if a.reference:
            del hidden, out, past
            for i,(r,p) in enumerate(zip(items,seqs)):
                answer=r["reference_ids"]
                ctx=torch.tensor([p+answer[:-1]],device=dev)
                h=[m.model(ctx,use_cache=False).last_hidden_state[0,len(p)-1:] for m in models]
                for j in range(0,len(answer),32):
                    target=torch.tensor(answer[j:j+32],device=dev)
                    record(project([v[j:j+32] for v in h]),target,torch.full_like(target,i),
                           torch.full_like(target,3),torch.arange(len(target),device=dev)+len(p)+j)
    finally:
        for f in streams: f.close()
    arrays={}
    for key in data[0]:
        x=torch.cat([d[key] for d in data]).cpu().numpy()
        if np.issubdtype(x.dtype,np.integer): x=x.astype(np.int32)
        elif not np.isfinite(x).all(): raise ValueError("Nonfinite scores: "+key)
        arrays[key]=x
    for i,(r,tokens) in enumerate(zip(items,seqs)):
        r["prompt_ids"]=tokens
        for b,key in ((1,"teacher"),(2,"student")):
            j=(arrays["branch"]==b)&(arrays["row"]==i)
            yy=arrays["token"][j].tolist()
            r[key]=tok.decode(yy,skip_special_tokens=True)
            r[key+"_capped"]=yy[-1] not in stops
    np.savez(path/"tokens.npz",**arrays)
    write(path/"examples.json",items)
    count=len(arrays["token"])
    if a.full:
        for f in streams:
            if Path(f.name).stat().st_size!=count*2*vocab*4: raise ValueError("Truncated full tensor")
    write(path/"done.json",dict(positions=count,shape=[count,2,vocab],examples=n))
    return count

def analyze(root,inspect=-1):
    cfg=read(root/"config.json")
    totals={}
    by_item=[]
    for folder in sorted(root.glob("batch_*")):
        if not (folder/"done.json").is_file(): continue
        items=read(folder/"examples.json")
        with np.load(folder/"tokens.npz",allow_pickle=False) as z:
            x={k:z[k] for k in z.files}
        x["agree"]=(x["t_top"][:,0]==x["s_top"][:,0])
        x["gap"]=x["t_logp"]-x["s_logp"]
        for i,r in enumerate(items):
            row=dict(index=r["index"],id=r["id"],split=r["split"],shard=folder.name)
            for b,label in enumerate(("prompt","teacher","student","reference")):
                j=np.flatnonzero((x["row"]==i)&(x["branch"]==b))
                if not len(j): continue
                stats=totals.setdefault((r["split"],label),Counter())
                stats["n"]+=len(j)
                stats["examples"]+=1
                for key in ("t_logp","s_logp","gap","agree","t_rank","s_rank","js","t_kl","s_kl","t_entropy","s_entropy"):
                    val=x[key][j].astype(float)
                    stats[key]+=val.sum().item()
                    row[label+"_"+key]=float(val.mean())
                if b in (1,2):
                    stats["capped"]+=int(r[label+"_capped"])
                    row[label+"_tokens"]=len(j)
                    dis=np.flatnonzero(~x["agree"][j])
                    row[label+"_first_disagreement"]=int(dis[0]) if len(dis) else None
                if r["index"]==inspect:
                    print(label, r[label])
                    print("position  tokenID   teacher_logp  student_logp  student_rank    JS")
                    for t in j:
                        print(f"{x['position'][t]:8} {x['token'][t]:8} {x['t_logp'][t]:13.4f} {x['s_logp'][t]:13.4f} {x['s_rank'][t]:12} {x['js'][t]:7.4f}")
            by_item.append(row)
    report=dict(processed=len(by_item),expected=cfg["rows"],groups={})
    for (s,b),c in totals.items():
        report["groups"][s+"/"+b]={k:v if k in ("n","examples","capped") else v/c["n"] for k,v in c.items()}
    write(root/"summary.json",report)
    write(root/"per_question.json",by_item)
    print(json.dumps(report,indent=1))
    return report

def run(a):
    root=Path(a.out)
    if a.analyze or a.inspect>=0:
        return analyze(root,a.inspect)
    items=prompts(a)
    print(len(items),"questions. Estimated completion storage assuming 150 generated tokens per model, excluding prompts:")
    n=len(items)*300
    print(f"Full vectors ~{n*2*151665*8/1e12:.3f} TB for 151665 tokens in the vocabulary; "
          f"selected-token summaries ~{n*(72+24*a.top)/1e9:.2f} GB plus metadata.")
    if a.plan: return
    global torch
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    if not torch.cuda.is_available(): raise SystemExit("Use a CUDA GPU or --self-test.")
    tok,st=[AutoTokenizer.from_pretrained(k) for k in (a.teacher,a.student)]
    if tok.get_vocab()!=st.get_vocab() or set(tok.get_vocab().values())!=set(range(len(tok))):
        raise ValueError("Token-by-token comparison needs identical, contiguous vocabularies.")
    seqs=[tok.encode(r["prompt"],add_special_tokens=False) for r in items]
    if a.reference:
        for r in items:
            ids=tok.encode(r["reference"],add_special_tokens=False)
            if not ids or ids!=st.encode(r["reference"],add_special_tokens=False): raise ValueError("Reference encoding mismatch")
            r["reference_ids"]=ids
    if any(not x or x!=st.encode(r["prompt"],add_special_tokens=False) for r,x in zip(items,seqs)):
        raise ValueError("Different prompt encodings or empty prompt")
    v=len(tok)
    if a.top>v: raise ValueError("top exceeds vocabulary")
    root.mkdir(parents=True,exist_ok=True)
    sz=72+24*a.top+(16*v if a.full else 0)
    cfg=dict(rows=len(items),teacher=a.teacher,student=a.student,top=a.top,full=a.full,
             batch=a.batch,max_new=a.max_new,answers_only=a.answers_only,vocab=v,reference=a.reference,
             inputs=hashlib.sha256(json.dumps([items,seqs],ensure_ascii=False).encode()).hexdigest(),
             script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    cfg["dtype"]=str(dtype)
    if (root/"config.json").exists():
        if read(root/"config.json")!=cfg: raise ValueError("Run configuration changed. Use a different --out.")
    elif any(root.iterdir()): raise ValueError("Choose an empty output directory.")
    write(root/"config.json",cfg)
    pending=[i for i in range(0,len(items),a.batch) if not (root/f"batch_{i:08d}"/"done.json").exists()]
    if not pending: return analyze(root)
    def bound(i):
        return sum(2*a.max_new+len(r.get("reference_ids",[]))+(0 if a.answers_only else len(x)-1)
                   for x,r in zip(seqs[i:i+a.batch],items[i:i+a.batch]))*sz
    def space(size):
        if shutil.disk_usage(root).free<size*1.05+2_000_000_000:
            raise SystemExit(f"Insufficient disk for this block (up to {size/1e9:.2f} GB). Reduce --batch or use compact mode.")
    print(f"Upper bound for remaining token arrays: {sum(map(bound,pending))/1e9:.2f} GB. Writes one batch at a time.",flush=True)
    space(bound(pending[0]))
    models=[AutoModelForCausalLM.from_pretrained(name,dtype=dtype,attn_implementation="sdpa",
             use_safetensors=True).to("cuda").eval().requires_grad_(False) for name in (a.teacher,a.student)]
    longest=max(len(x)+max(a.max_new,len(r.get("reference_ids",[]))) for x,r in zip(seqs,items))
    if any(m.lm_head.out_features<v or longest>m.config.max_position_embeddings for m in models):
        raise ValueError("Vocabulary or maximum context incompatible with this run")
    stops=set()
    for m in models:
        eos=m.generation_config.eos_token_id
        stops.update(eos if isinstance(eos,list) else [eos])
    stops.update([tok.eos_token_id,st.eos_token_id])
    stops.discard(None)
    write(root/"vocab.json",[tok.convert_ids_to_tokens(i) for i in range(v)])
    details=dict(stops=sorted(stops),models=[getattr(m.config,"_commit_hash",None) for m in models],
                 axes=["position_record","model (teacher=0, student=1)","shared token id"])
    if (root/"models.json").exists() and read(root/"models.json")!=details: raise ValueError("Model revision changed")
    write(root/"models.json",details)
    start=time.monotonic()
    with torch.inference_mode():
        for step,i in enumerate(pending,1):
            space(bound(i))
            path=root/f"batch_{i:08d}"
            path.mkdir(exist_ok=True)
            count=batch_run(a,models,tok,items[i:i+a.batch],seqs[i:i+a.batch],v,stops,path)
            elapsed=time.monotonic()-start
            print(f"{step}/{len(pending)} batches, {count} positions, elapsed {elapsed:.1f}s, "
                  f"rough remaining {elapsed*(len(pending)-step)/step/60:.1f} min",flush=True)
    analyze(root)

def test(a,Config,Model):
    import tempfile
    torch.manual_seed(90)
    torch.set_num_threads(2)
    cfg=Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
               num_key_value_heads=2,head_dim=8,pad_token_id=0,bos_token_id=1,eos_token_id=2)
    cfg._attn_implementation="sdpa"
    models=[Model(cfg).eval(),Model(cfg).eval()]
    class Tok:
        pad_token_id=0
        def decode(self,x,**kw): return str(x)
    a.max_new,a.top,a.full,a.answers_only,a.reference=5,5,True,False,True
    prompts_=[[1,3,5],[1,4,6,7,8]]
    items=[dict(index=i,id=i,split="toy",prompt="tiny",reference="test",reference_ids=[5,9,11]) for i in range(2)]
    with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
        root=Path(tmp)
        path=root/"batch_00000000"
        path.mkdir()
        write(root/"config.json",dict(rows=2))
        n=batch_run(a,models,Tok(),items,prompts_,64,set(),path)
        assert n==32
        raw=np.fromfile(path/"logits.f32","<f4").reshape(n,2,64)
        lp=np.fromfile(path/"logp.f32","<f4").reshape(n,2,64)
        with np.load(path/"tokens.npz") as z:
            for i,p in enumerate(prompts_):
                for b in (1,2,3):
                    idx=np.flatnonzero((z["row"]==i)&(z["branch"]==b))
                    js=np.r_[np.flatnonzero((z["row"]==i)&(z["branch"]==0)),idx]
                    seq=torch.tensor([p+z["token"][idx].tolist()])
                    for k,m in enumerate(models):
                        ref=m(seq).logits[0,:-1]
                        np.testing.assert_allclose(ref.numpy(),raw[js,k],atol=1e-5)
                        np.testing.assert_allclose(ref.log_softmax(-1).numpy(),lp[js,k],atol=1e-5)
                        np.testing.assert_allclose(z[("t","s")[k]+"_logp"][js],lp[js,k,z["token"][js]],atol=1e-5)
                    if b<3: assert np.all(z[("t","s")[b-1]+"_rank"][idx]==1)
                    else: assert z["token"][idx].tolist()==[5,9,11]
        assert analyze(root)["processed"]==2
        print("PASS: tiny CPU models, both paths, full distributions and alignment")
if __name__=="__main__":
    a=options()
    if a.self_test:
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        test(a,Qwen2Config,Qwen2ForCausalLM)
    else: run(a)
