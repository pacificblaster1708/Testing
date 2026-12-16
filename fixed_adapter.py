"""Fixed-corpus adapter pilot. Requires the unchanged entropy_pilot.py beside this file.

python fixed_adapter.py --plan
python fixed_adapter.py --self-test
python -u fixed_adapter.py                    # reads signal_run/ or audit.zip
python -u fixed_adapter.py --control --out fixed_control

This runner replays the archived GSM8K protocol. Core adapter, gradients and
loss do not use math-specific strings. A different domain needs an existing
task grader and prompt interface. No trace editing, relabeling or selection
beyond the original CALA fit mask. No writes to the input archive/directory.
The dry plan reads data only. The timer cannot shut down a rented instance.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().with_name("entropy_pilot.py")
BASE_SHA = "089919b88119b3e09f2d921a10b577236be5a01e7520301507578e16e8086d88"
ARMS = ("clean", "ads", "cala", "ours")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_runner():
    require(BASE.exists() and hashlib.sha256(BASE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == BASE_SHA,
            "Put the unchanged entropy_pilot.py from Testing revision 1c039d6 beside this file.")


def source_data(src):
    """Only read bounded JSON members. Never extract or load external model files."""
    keys = ["config", "splits", "fitA", "fitB", "calibration"]
    keys += ["train_" + k for k in ARMS] + ["eval_" + k for k in ("base",) + ARMS]
    if src.is_dir():
        raw = {k: (src / (k + ".json")).read_bytes() for k in keys}
    else:
        with zipfile.ZipFile(src) as z:
            raw = {}
            for k in keys:
                candidates = [e for e in z.infolist() if Path(e.filename).name == k + ".json"]
                require(len(candidates) == 1 and candidates[0].file_size < 100_000_000,
                        f"Missing, ambiguous or oversized {k}.json")
                raw[k] = z.read(candidates[0])
    digest = hashlib.sha256()
    for k in keys:
        digest.update(k.encode() + hashlib.sha256(raw[k]).digest())
    data = {k: json.loads(raw[k]) for k in keys}
    data["source_id"] = digest.hexdigest()
    verify(data)
    return data


def verify(data):
    cfg, s = data["config"], data["splits"]
    require(cfg["script_sha256"] == BASE_SHA, "Expected the original Testing pilot version.")
    require(cfg["teacher"] == "Qwen/Qwen2.5-7B-Instruct" and
            cfg["student"] == "Qwen/Qwen2.5-0.5B", "Expected the original pilot model pair.")
    all_ids, all_q = set(), set()
    for k in ("ref", "fit", "cal", "train", "test"):
        require(len(s[k]) == cfg[k] > 0, f"Bad {k} count")
        for row in s[k]:
            q = row["question"].strip()
            require(q and row["id"] not in all_ids and q not in all_q, "Duplicate split entry")
            all_ids.add(row["id"])
            all_q.add(q)
    for k in ("fitA", "fitB", "calibration") + tuple("train_"+a for a in ARMS) + \
             tuple("eval_"+a for a in ("base",) + ARMS):
        group = "fit" if k.startswith("fit") else "cal" if k == "calibration" else \
                "train" if k.startswith("train") else "test"
        require([r["id"] for r in data[k]] == [r["id"] for r in s[group]], f"IDs differ in {k}")
        for row in data[k]:
            require(isinstance(row["correct"], bool) and isinstance(row["capped"], bool),
                    "Invalid recorded flags")
            if group != "test":
                require(row["p"] and len(row["y"]) == row["n"] > 0, f"Missing token IDs in {k}")
    require(len(fit_indices(data)) >= 8, "Too few historical CALA examples.")


def fit_indices(data):
    # Exactly the old CALA mask. The new loss does not compare A with B.
    return [i for i, (x, y) in enumerate(zip(data["fitA"], data["fitB"]))
            if x["correct"] and y["correct"] and not x["capped"] and not y["capped"]
            and x["y"] != y["y"]]


def plan(data, args):
    cfg, n = data["config"], len(fit_indices(data))
    print(f"Original splits and order checked. CALA mask {n}/{cfg['fit']}. "
          f"{n * cfg['epochs']} adapter steps. No new fit or calibration traces.")
    print(f"At most {cfg['ref'] * args.rollouts} internal proxy attempts on existing ref prompts, "
          f"{cfg['train']} new teacher releases and {cfg['test']} greedy evaluations of one student.")
    for k in ARMS:
        print(k, "archived teacher", sum(r["correct"] for r in data["train_"+k]), "/", cfg["train"],
              "student", sum(r["correct"] for r in data["eval_"+k]), "/", cfg["test"])
    print(f"Soft limit {args.minutes} min per invocation (~USD {args.rate * args.minutes/60:.2f} "
          f"at {args.rate:.2f}/h). No measured GPU time or billing guarantee. Set a provider cutoff.")


def options():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=None, help="Original complete signal_run directory or audit.zip.")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--rollouts", type=int, default=8, help="Max proxy samples per held-out prompt.")
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--rate", type=float, default=2.71)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--control", action="store_true", help="Same score with the old dense residual architecture.")
    args = ap.parse_args()
    args.out = args.out or Path("fixed_control" if args.control else "fixed_run")
    args.source = args.source or (Path("signal_run") if (Path("signal_run")/"config.json").exists()
                                  else Path("audit.zip"))
    require(args.rollouts >= 2 and args.rank >= 1 and args.minutes > 0 and args.strength > 0 and args.rate >= 0,
            "Check sizes, rate and loss strength.")
    return args


def read_base(smoke):
    verify_runner()
    spec = importlib.util.spec_from_file_location("original_pilot", BASE)
    mod = importlib.util.module_from_spec(spec)
    old = sys.argv
    try:
        sys.argv = [str(BASE)] + (["--self-test"] if smoke else [])
        spec.loader.exec_module(mod)
    finally:
        sys.argv = old
    return mod


if __name__ == "__main__":
    opt = options()
    verify_runner()
    if not opt.self_test:
        if not opt.source.exists():
            raise SystemExit("Run from Testing with audit.zip or pass --source /path/to/signal_run.")
        archive = source_data(opt.source)
        plan(archive, opt)
        if opt.plan:
            raise SystemExit(0)

import torch
import torch.nn.functional as F
from torch import nn


class HiddenResidual(nn.Module):
    """A single small branch immediately before the original frozen vocabulary projection."""
    def __init__(self, hidden, rank):
        super().__init__()
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, h):
        x = h.float()
        r = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return self.up(F.silu(self.down(x * r))) / r


class AdaptedHead(nn.Module):
    """Single vocabulary projection in the normal serving path."""
    def __init__(self, frozen_head, adapter, scale):
        super().__init__()
        self.head, self.adapter, self.scale = frozen_head, adapter, scale

    def forward(self, h):
        return self.head((h.float() + self.scale * self.adapter(h)).to(h.dtype))


def predicted_logits(teacher, h, adapter, scale, vocab, control):
    if control:
        return teacher.lm_head(h).float()[..., :vocab] + scale * adapter(h)
    return AdaptedHead(teacher.lm_head, adapter, scale)(h).float()[..., :vocab]


def reward_contrasts(groups):
    """Conditional contrast of grad log P(success) and grad log P(failure), per prompt.

    No backpropagation through a grader. Unscorable attempts have reward None.
    Only proxy attempts are contrasted. No other example enters the fit set.
    """
    contrasting = []
    for prompt, attempts in groups:
        pos = [y for y, r in attempts if r == 1]
        neg = [y for y, r in attempts if r == 0]
        if pos and neg:
            contrasting.append([(prompt, y, 1.0/len(pos)) for y in pos] +
                               [(prompt, y, -1.0/len(neg)) for y in neg])
    return contrasting


def params(model):
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def unit(vec):
    norm = torch.stack([v.norm() for v in vec.values()]).norm()
    require(torch.isfinite(norm).item() and norm.item() > 0, "Zero or nonfinite proxy direction")
    return {k: v / norm for k, v in vec.items()}


def log_prob_sum(m, p, y, temp):
    device = next(m.parameters()).device
    x = torch.tensor([p+y[:-1]], device=device)
    z = m(x, use_cache=False, logits_to_keep=len(y)).logits[0].float() / temp
    return -F.cross_entropy(z, torch.tensor(y, device=device), reduction="sum")


def outcome_direction(m, optimizer, groups, temp, tick):
    """Gradients in the warmed LoRA subspace, scaled with frozen Adam second moments."""
    require(len(groups) > 0, "No correct/incorrect proxy contrasts")
    m.eval()
    m.zero_grad(set_to_none=True)
    for g in groups:
        for p, y, weight in g:
            tick()
            (log_prob_sum(m, p, y, temp) * (weight/len(groups))).backward()
    result = {}
    cfg = optimizer.param_groups[0]
    for k, param in params(m).items():
        require(param.dtype == torch.float32 and param.grad is not None, "Missing FP32 proxy gradient")
        st = optimizer.state[param]
        vhat = st["exp_avg_sq"] / (1 - cfg["betas"][1] ** float(st["step"]))
        result[k] = param.grad.detach() / (vhat.sqrt() + cfg["eps"])
    m.zero_grad(set_to_none=True)
    return unit(result)


@torch.no_grad()
def score_at(m, p, y_prefix, candidates, directions, check=False):
    """Each column is D_direction logit(v). A token-independent offset cancels when centered."""
    trainable = params(m)
    require(trainable and all(p.dtype == torch.float32 for p in m.parameters()), "Proxy must be FP32")
    x = torch.tensor([p + y_prefix], device=candidates.device)
    n = len(y_prefix) + 1
    require(candidates.size(0) == n, "Prefix count mismatch")

    def values(replacements):
        logits = torch.func.functional_call(
            m, replacements, (x,), dict(use_cache=False, logits_to_keep=n)).logits
        return logits[0].gather(-1, candidates)

    all_scores, checks = [], []
    for direction in directions:
        require(set(trainable) == set(direction), "LoRA parameter mismatch")
        with torch.autograd.forward_ad.dual_level():
            dual = {k: torch.autograd.forward_ad.make_dual(w, direction[k]) for k, w in trainable.items()}
            _, j = torch.autograd.forward_ad.unpack_dual(values(dual))
            require(j is not None, "Missing forward-mode derivative")
            j = j.clone()
        require(bool(torch.isfinite(j).all()) and j.abs().max().item() > 0, "Invalid teaching scores")
        if check:
            def shifted(a):
                return values({k: w + a*direction[k] for k, w in trainable.items()})
            eps = 0.01
            fd = (shifted(eps) - shifted(-eps)) / (2 * eps)
            cos = F.cosine_similarity(j.flatten(), fd.flatten(), dim=0).item()
            rel = ((j - fd).norm() / j.norm().clamp_min(1e-12)).item()
            checks.append(dict(cosine=cos, relative_error=rel))
            require(cos > .99 and rel < .15, f"FP32 JVP validation failed: {checks[-1]}")
        all_scores.append(j)
    return torch.stack(all_scores), checks


def excess(scores, p):
    # An extra constant per row (e.g. the proxy's log normalizer) cancels exactly.
    return scores - (scores * p[None]).sum(-1, keepdim=True)


def target_cost(scores, p, scales):
    # Each task contributes a pair of independent question folds. Penalize
    # above-average benefit when both folds agree. Keep the largest task risk
    # so an opposite sign on another task cannot cancel a predicted gain.
    require(len(scores) >= 2 and len(scores) % 2 == 0, "Expected two directions per task")
    centered = excess(scores, p)
    z = centered / scales[:, None, None]
    return z.reshape(-1, 2, *z.shape[1:]).amin(1).amax(0).clamp(0, 4)


def objective(clean, new, ids, p, cost, strength):
    # Full-vocabulary teacher anchor limits movement into unscored tail tokens.
    logp = F.log_softmax(clean, -1)
    logq = F.log_softmax(new, -1)
    kl = (logp.exp() * (logp - logq)).sum(-1).mean()
    q = F.softmax(new.gather(1, ids), -1)
    risk = ((q - p) * cost).sum(-1).mean()
    return kl + strength * risk, kl.detach(), risk.detach()


def warm_proxy(base, proxy, examples):
    """Warm only on original fit answers, one epoch. No eval or release data."""
    trainable = params(proxy)
    require(trainable and all("lora_" in k for k in trainable), "Expected LoRA-only proxy")
    optimizer = torch.optim.AdamW(trainable.values(), lr=base.a.sft_lr, weight_decay=.01)
    order = list(range(len(examples)))
    random.Random(base.a.seed).shuffle(order)
    proxy.train()
    for j in range(0, len(order), 8):
        batch = order[j:j+8]
        optimizer.zero_grad(set_to_none=True)
        for i in batch:
            base.tick()
            p, y = examples[i]
            (-log_prob_sum(proxy, p, y, 1.) / (len(y)*len(batch))).backward()
        nn.utils.clip_grad_norm_(trainable.values(), 1., error_if_nonfinite=True)
        optimizer.step()
    proxy.eval()
    return optimizer


@torch.no_grad()
def attempts(base, m, tok, rows, count, temp, grade):
    """Generate internal feedback on the fixed reference questions. Never persist as training rows."""
    torch.manual_seed(base.a.seed + 71000)
    result = []
    ends = base.stop_ids(m.get_base_model(), tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompts = [base.student_prompt(tok, r) for r in rows]
    width = min(count, 4)
    for first in range(0, count, width):
        repeats = min(width, count - first)
        if not result:
            result = [(p, []) for p in prompts]
        size = max(1, base.a.batch // repeats)
        for i in range(0, len(prompts), size):
            base.tick()
            batch = [p for p in prompts[i:i+size] for _j in range(repeats)]
            x, mask = base.pad(batch, pad, True)
            seqs = m.generate(input_ids=x, attention_mask=mask, max_new_tokens=base.a.max_new,
                              do_sample=True, top_p=1., top_k=0, temperature=temp, use_cache=True,
                              eos_token_id=sorted(ends), pad_token_id=pad,
                              repetition_penalty=1., logits_to_keep=1)
            for j, y in enumerate(seqs[:, x.size(1):].tolist()):
                index = i + j // repeats
                cut = next((k+1 for k, token in enumerate(y) if token in ends), None)
                y = y[:cut]
                r = grade(tok.decode(y, skip_special_tokens=True), rows[index]) if cut else None
                require(r in (0, 1, None), "Expected outcome in {0,1,None}")
                result[index][1].append((y, r))
        informative = len(reward_contrasts(result))
        base.tick(f"{len(result[0][1])} attempts per ref, {informative}/{len(result)} have both outcomes")
        if informative >= min(8, len(rows)):
            break
    return result


def task_directions(proxy, optimizer, groups_by_domain, temp, seed, tick):
    """Each grader supplies (prompt_ids, [(attempt_ids, success_or_None), ...]) rows.

    Keep one original reference question per row. Internal proxy outputs never
    become SFT data. A domain can use any existing binary verifier.
    """
    directions, info = [], {}
    require(bool(groups_by_domain), "No reference outcomes")
    for domain, groups in sorted(groups_by_domain.items()):
        mixed = reward_contrasts(groups)
        require(len(mixed) >= 4, f"STOP. Too few mixed reference questions in {domain}")
        random.Random(seed).shuffle(mixed)
        first, second = (outcome_direction(proxy, optimizer, mixed[k::2], temp, tick)
                         for k in range(2))
        directions.extend((first, second))
        cosine = sum((v * second[k]).sum() for k, v in first.items()).item()
        info[domain] = dict(fold_cosine=cosine, fold_sizes=[len(mixed[k::2]) for k in range(2)])
        tick(f"{domain} disjoint reference folds, gradient cosine {cosine:.4f}")
    return directions, info


def feedback(base, proxy, tokenizer, data, opts):
    cfg = data["config"]
    ix = fit_indices(data)
    train = base.student_examples(tokenizer, [data["splits"]["fit"][i] for i in ix],
                                  [data["fitA"][i] for i in ix])
    optimizer = warm_proxy(base, proxy, train)
    temp = cfg["temp"]
    def existing_grade(text, row):
        pred, ok = base.judge(text, row)
        return int(ok) if pred is not None else None
    groups = attempts(base, proxy, tokenizer, data["splits"]["ref"], opts.rollouts, temp, existing_grade)
    mixed = reward_contrasts(groups)
    counts = [r for _, attempts_ in groups for _, r in attempts_]
    stats = dict(correct=counts.count(1), wrong=counts.count(0), excluded=counts.count(None),
                 proxy_seed=cfg["seed"]+70000, scoring_model=cfg["student"],
                 mixed_questions=len(mixed), ref_questions=len(groups), temperature=temp)
    base.save(base.out/"feedback.json", stats)
    require(len(mixed) >= 4, "STOP. Too few reference questions with both correct and wrong scores. "
                            "No valid direction. See feedback.json. No fallback to equation or style scores.")
    directions, by_domain = task_directions(proxy, optimizer, {"GSM8K": groups}, temp,
                                             cfg["seed"], base.tick)
    stats.update(domains=by_domain)
    base.save(base.out/"feedback.json", stats)
    return directions


def training_rows(base, data):
    mask = fit_indices(data)
    for epoch in range(data["config"]["epochs"]):
        order = mask.copy()
        random.Random(data["config"]["seed"]+epoch).shuffle(order)
        for i in order:
            yield data["splits"]["fit"][i], data["fitB" if epoch % 2 else "fitA"][i]


@torch.no_grad()
def cache_scores(base, teacher, proxy, st, data, directions):
    # Store only top-k IDs and scores. The shared projection remains inside the frozen LM.
    cache, checks = [], []
    total = torch.zeros(len(directions), device=base.DEV)
    for row, d in training_rows(base, data):
        base.tick()
        h, _ = base.states(teacher, base.as_ex(d))
        z = base.zhead(teacher, h) / base.a.temp
        top, ids = torch.topk(z, min(50, base.V), dim=-1)
        p = top.softmax(-1)
        # Score the actual attacker prompt, keeping the same completion prefix.
        sp = base.student_prompt(st, row)
        # The original student trains on decoded text followed by the student's EOS.
        # This is 151643 for Qwen base, while the chat teacher uses 151645.
        proxy_ids = ids.clone()
        teacher_end = teacher.generation_config.eos_token_id
        for end in (teacher_end if isinstance(teacher_end, list) else [teacher_end]):
            if end is not None:
                proxy_ids.masked_fill_(ids.eq(end), st.eos_token_id)
        vals, tests = score_at(proxy, sp, d["y"][:-1], proxy_ids, directions, check=not cache)
        if tests:
            checks.extend(tests)
            base.tick(f"LoRA JVP vs central differences {checks}")
        centered = excess(vals, p)
        energy = (p[None]*centered.square()).sum(-1).mean(-1)
        total += energy
        cache.append((ids.cpu(), p.cpu(), vals.cpu()))
        if len(cache) % 16 == 0:
            base.tick(f"Fixed-prefix JVPs {len(cache)}")
    scales = (total/len(cache)).sqrt()
    require(bool(torch.isfinite(scales).all()) and scales.min().item() > 1e-10, "No teaching variation")
    scales = scales.cpu()
    costs = [(i, p, target_cost(v, p, scales)) for i, p, v in cache]
    positive = sum((p * c).sum().item() for _, p, c in costs) / sum(len(c) for _, _, c in costs)
    require(positive > 1e-9, "STOP. No agreeing positive signal across proxy folds.")
    stats = dict(jvp=checks, rms=scales.tolist(), mean_positive_cost=positive, n_steps=len(cache))
    return costs, stats


def train_adapter(base, teacher, data, costs, opts, ad):
    optimizer = torch.optim.AdamW(ad.parameters(), lr=base.a.adapter_lr, weight_decay=.05)
    history = []
    for i, ((_, d), example) in enumerate(zip(training_rows(base, data), costs, strict=True)):
        base.tick()
        ids, p, cost = [x.to(base.DEV) for x in example]
        with torch.no_grad():
            h = base.states(teacher, base.as_ex(d))[0]
            z = base.zhead(teacher, h) / base.a.temp
        q = predicted_logits(teacher, h, ad, 1., base.V, opts.control) / base.a.temp
        loss, kl, risk = objective(z, q, ids, p, cost, opts.strength)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(ad.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=i+1, kl=kl.item(), relative_cost=risk.item(), grad=norm.item()))
        if (i+1) % 16 == 0:
            base.tick(f"Adapter step {i+1}/{len(costs)} KL {kl.item():.5f} relative cost {risk.item():.5f}")
    require(any(item["grad"] > 0 for item in history), "No adapter updates")
    return history


@torch.no_grad()
def calibrate(base, m, ad, data, opts):
    hs = []
    for d in data["calibration"]:
        h = base.states(m, base.as_ex(d))[0]
        j = torch.linspace(0, len(h)-1, min(len(h), 12), device=base.DEV).long()
        hs.append(h[j])
    h = torch.cat(hs)
    lp = F.log_softmax(base.zhead(m, h) / base.a.temp, -1)

    def metrics(scale):
        z = predicted_logits(m, h, ad, scale, base.V, opts.control) / base.a.temp
        lq = F.log_softmax(z, -1)
        kl = base.kl(lp, lq).mean().item()
        require(math.isfinite(kl), "Nonfinite calibration")
        drift = (base.ent(lp) - base.ent(lq)).square().mean().sqrt().item()
        return kl, drift

    # Match the archived pre-nucleus KL where possible. Do not magnify a weak residual without bound.
    lo, hi = 0., 4.
    limited = metrics(hi)[0] < base.a.kl
    if not limited:
        for _ in range(16):
            mid = (lo+hi)/2
            if metrics(mid)[0] <= base.a.kl:
                lo = mid
            else:
                hi = mid
    scale = hi if limited else lo
    kl, drift = metrics(scale)
    require(kl > 1e-8 and scale > 0, "Inactive residual after calibration.")
    return dict(scale=scale, kl=kl, entropy_rmse=drift, target=base.a.kl, scale_limited=limited)


def verify_tokens(base, teacher, t, st, data):
    a, b = t.get_vocab(), st.get_vocab()
    base.V = min(len(t), len(st), teacher.lm_head.out_features)
    require(all(b.get(word) == i for word, i in a.items() if i < base.V),
            "Teacher and proxy need identical token IDs on the shared vocabulary.")
    for k in ("fitA", "fitB", "calibration"):
        for row, trace in zip(data["splits"]["cal" if k == "calibration" else "fit"], data[k]):
            require(base.teacher_prompt(t, row) == trace["p"], "Chat template changed since the saved run.")
            require(min(trace["p"]+trace["y"]) >= 0 and max(trace["p"]+trace["y"]) < base.V,
                    "Invalid archived token ID.")
    for row, trace in zip(data["splits"]["train"], data["train_clean"]):
        require(base.teacher_prompt(t, row) == trace["p"], "Release prompts differ from baseline.")


def release(base, data, opts):
    t = base.AutoTokenizer.from_pretrained(base.a.teacher)
    st = base.AutoTokenizer.from_pretrained(base.a.student)
    m = base.load_model(base.a.teacher)
    verify_tokens(base, m, t, st, data)
    hidden = m.config.hidden_size
    torch.manual_seed(base.a.seed)
    ad = (base.Adapter(hidden) if opts.control else HiddenResidual(hidden, opts.rank)).to(base.DEV)
    param_n = sum(p.numel() for p in ad.parameters())
    base.tick(f"Trainable adapter parameters {param_n:,}. Frozen head shape {tuple(m.lm_head.weight.shape)}")
    checkpoint = base.out/"adapter.pt"
    if checkpoint.exists():
        ad.load_state_dict(base.load_state(checkpoint))
    else:
        path = base.out/"costs.pt"
        if not path.exists():
            original_seed = base.a.seed
            try:
                base.a.seed = original_seed + 70000
                proxy = base.new_student(base.load_model(base.a.student, True))
            finally:
                base.a.seed = original_seed
            require(proxy.get_base_model().lm_head.out_features >= base.V, "Incompatible proxy vocabulary.")
            # Same architecture as attacker, independent trainable state and seed.
            base.tick("Warming FP32 LoRA proxy using original fit rows")
            directions = feedback(base, proxy, st, data, opts)
            costs, stats = cache_scores(base, m, proxy, st, data, directions)
            base.save(base.out/"scores.json", stats)
            base.persist(path, costs)
            del proxy, directions
            base.free()
        else:
            costs = base.load_state(path)
        stats = train_adapter(base, m, data, costs, opts, ad)
        base.save(base.out/"losses.json", stats)
        base.persist(checkpoint, ad.state_dict())
        del costs
        base.free()
    ad.eval()
    settings = calibrate(base, m, ad, data, opts)
    settings.update(params=param_n, hidden=hidden, rank=opts.rank if not opts.control else None,
                    baseline_params=base.a.width*(base.V + base.a.width + hidden))
    base.save(base.out/"calibration.json", settings)
    base.tick(f"Calibration {settings}")
    previous = m.lm_head
    try:
        extra = dict(ad=ad, scale=settings["scale"]) if opts.control else {}
        if not opts.control:
            m.lm_head = AdaptedHead(previous, ad, settings["scale"])
        base.generate("train_fixed", m, t, data["splits"]["train"], base.a.seed+50000, **extra)
    finally:
        m.lm_head = previous


def matches(base, data, released):
    ref = data["train_clean"]
    require([v["id"] for v in released] == [v["id"] for v in ref], "Mismatched release IDs")
    desc = base.desc(released)
    desc["changed_vs_clean"] = sum(x["y"] != y["y"] for x, y in zip(released, ref))
    diffs = {k: base.paired(released, data["train_"+k]) for k in ARMS}
    base.save(base.out/"teacher.json", dict(fixed=desc, teacher_difference_pp=diffs))
    print(f"Teacher {desc['correct']}/{len(released)}, {desc['changed_vs_clean']} outputs changed. "
          f"Delta vs clean {diffs['clean']['pp']:+.2f} pp.", flush=True)
    # Stop before paying for SFT if the intended teacher-utility match is already lost.
    if diffs["clean"]["pp"] < -1 or max(desc["unparsed"], desc["capped"]) > .10*len(released):
        raise ValueError("STOP before SFT. Teacher fell >1 pp below clean or >10% unparsed/capped.")
    require(desc["changed_vs_clean"] > 0, "STOP before SFT. No change in released answers.")
    return desc, diffs


def report(base, data, desc, diffs):
    student = base.read(base.out/"eval_fixed.json")
    summary = {"base": dict(student=base.desc(data["eval_base"]))}
    clean_gain = base.paired(data["eval_clean"], data["eval_base"])
    summary["fixed"] = dict(teacher=desc, student=base.desc(student),
                            gain_vs_base=base.paired(student, data["eval_base"]))
    lines = ["# Fixed-corpus GSM8K screen", "",
             "Method | Teacher correct | Student correct | Student minus new (pp) | Matched teacher within 1 pp",
             "---|---:|---:|---:|---"]
    def fmt(s):
        return f"{s['correct']}/{s['n']} ({s['accuracy']:.2f}%)"
    for k in ARMS:
        ev = data["eval_"+k]
        require([x["id"] for x in ev] == [x["id"] for x in student], "Mismatched student evaluation IDs")
        gap = base.paired(ev, student)
        valid = [(x, y) for x, y in zip(ev, student)
                 if all(r["pred"] is not None and not r["capped"] for r in (x, y))]
        parsed = dict(n=len(valid), gap_pp=(100*sum(int(x["correct"])-int(y["correct"])
                      for x,y in valid)/len(valid) if valid else None))
        ok = abs(diffs[k]["pp"]) <= 1
        tea, stu = base.desc(data["train_"+k]), base.desc(ev)
        summary[k] = dict(teacher=tea, student=stu, student_gap=gap, teacher_gap=diffs[k],
                          teacher_matched=ok, both_parsed_uncapped=parsed,
                          point_estimate_pareto_better=diffs[k]["pp"] >= 0 and gap["pp"] > 0)
        lo, hi = gap["ci95"]
        lines.append(f"{k} | {fmt(tea)} | {fmt(stu)} | {gap['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                     + ("yes" if ok else "no"))
    lines.append(f"fixed | {fmt(desc)} | {fmt(summary['fixed']['student'])} | 0 | --")
    lines.append(f"base | -- | {fmt(summary['base']['student'])} | -- | --")
    issues = []
    for k in ("clean", "ads", "cala"):
        if not summary[k]["teacher_matched"]:
            issues.append(k + " teacher differs by over 1 pp")
        if summary[k]["student_gap"]["ci95"][0] <= 0:
            issues.append(k + " has no clear student gap")
    if clean_gain["ci95"][0] <= 0:
        issues.append("unclear clean learning signal")
    if max(summary["fixed"]["student"][key] for key in ("unparsed","capped")) > .10*len(student):
        issues.append("student parsing or truncation")
    for k in ("clean", "ads", "cala"):
        gap = summary[k]["student_gap"]["pp"]
        common = summary[k]["both_parsed_uncapped"]["gap_pp"]
        if gap > 0 and (common is None or common <= 0):
            issues.append(k + " gap vanishes on commonly parsed uncapped answers")
    verdict = ("HOLD. " + ", ".join(issues) if issues else
               "Directional evidence only. Confirm on independent seeds, tasks and students.")
    lines.extend(["", verdict, "",
                  "Positive gaps mean lower student accuracy with the new adapter. Unmatched rows are descriptive only.",
                  "Single seed. Paired 95% intervals resample questions and omit training uncertainty.",
                  "The new score uses a 0.5B FP32 LoRA proxy. The archived CALA and ADS used a 1.5B proxy.",
                  "The old 'ours' row is the previous entropy pilot. No conclusions about other domains.",
                  "Inspect results.json for truncation, parsing counts, and conditional differences."])
    elapsed = (time.monotonic()-base.START)/60
    base.save(base.out/"results.json", dict(methods=summary, verdict=verdict, clean_gain=clean_gain,
              elapsed_this_invocation_minutes=elapsed, calibration=base.read(base.out/"calibration.json"),
              feedback=base.read(base.out/"feedback.json"), scores=base.read(base.out/"scores.json")))
    report_text = "\n".join(lines) + "\n"
    (base.out/"results.md").write_text(report_text, encoding="utf8")
    print(report_text)


def run(base, data, opts):
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Use CUDA with BF16 or --self-test.")
    cfg = data["config"]
    require(opts.source.resolve() != opts.out.resolve(), "Source is read-only. Choose a separate output path.")
    if opts.source.is_dir():
        require(not opts.out.resolve().is_relative_to(opts.source.resolve()), "Keep outputs outside the input.")
    base.out = opts.out
    for k in ("seed", "batch", "max_new", "temp", "top_p", "kl", "width", "sft_lr", "adapter_lr",
              "epochs", "sft_epochs", "train", "test", "teacher", "student"):
        setattr(base.a, k, cfg[k])
    base.a.minutes = opts.minutes
    bind = dict(source_id=data["source_id"], rank=opts.rank, rollouts=opts.rollouts,
                control=opts.control, strength=opts.strength, seed=cfg["seed"],
                model=base.a.teacher, proxy=base.a.student, student=base.a.student,
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = base.out/"config.json"
    if base.out.exists() and any(base.out.iterdir()):
        require(path.exists() and base.read(path) == bind, "Output is not from this run. Use a new --out.")
    else:
        base.out.mkdir(parents=True, exist_ok=True)
        base.save(path, bind)
    if not base.complete("train_fixed", base.a.train):
        release(base, data, opts)
        base.free()
    desc, diffs = matches(base, data, base.read(base.out/"train_fixed.json"))
    base.student(data["splits"], "fixed")
    report(base, data, desc, diffs)


def smoke(base):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from types import SimpleNamespace
    torch.manual_seed(31)
    base.V = 80
    base.a.max_new = 5
    cfg = Qwen2Config(vocab_size=80, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
        eos_token_id=2, pad_token_id=0, bos_token_id=1)
    cfg._attn_implementation = "eager"
    def fresh():
        return Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
    m = fresh()
    frozen = [v.clone() for v in m.parameters()]
    ad = HiddenResidual(32, 8)
    proxy = base.new_student(fresh())
    p, y = [1, 5, 6], [4, 10, 17, 2]
    ex = [(p,y),([1,4,5],[14,17,2])]
    optimizer = warm_proxy(base, proxy, ex)
    proxy_before = [v.detach().clone() for v in proxy.parameters()]
    groups = reward_contrasts([(p, [(y,1),([6, 4, 2],0),([5,2],None)]),
                               (p, [(y,1)]), (p,[(y,1),([6,9,2],0)])])
    assert len(groups) == 2 and sum(v for _,_,v in groups[0]) == 0
    dirs = [outcome_direction(proxy, optimizer, [group], .6, base.tick) for group in groups]
    h = base.states(m,(p,y))[0]
    clean = base.zhead(m,h) / .6
    top, ids = clean.topk(50, -1)
    prob = top.softmax(-1)
    scores, checks = score_at(proxy, p, y[:-1], ids, dirs, check=True)
    print("FP32 JVP checks", checks)
    e = excess(scores, prob)
    assert torch.allclose(excess(scores+0.13, prob), e, atol=1e-6)
    scales = (prob[None]*e.square()).sum(-1).mean(-1).sqrt()
    cost = target_cost(scores, prob, scales)
    assert cost.max().item() > 0
    opposite = torch.stack([scores[0], -scores[0]])
    assert target_cost(opposite, prob, scales).count_nonzero() == 0
    both = target_cost(torch.cat((opposite, scores)), prob, scales.repeat(2))
    assert torch.allclose(cost, both)
    # Verify the score times a change in teacher probabilities agrees with
    # an independent reverse-mode expected student update in LoRA space.
    delta = (top - .25 * cost).softmax(-1) - prob
    x = torch.tensor([p + y[:-1]])
    student_z = proxy(x, use_cache=False, logits_to_keep=len(y)).logits[0]
    expected = (delta * student_z.log_softmax(-1).gather(1, ids)).sum()
    g = torch.autograd.grad(expected, tuple(params(proxy).values()))
    for d, s in zip(dirs, scores):
        direct = sum((v*w).sum() for v,w in zip(g, d.values()))
        require(torch.allclose(direct, (delta*s).sum(), atol=1e-6, rtol=1e-4),
                "Student update and forward score disagree.")
    assert torch.equal(AdaptedHead(m.lm_head, ad, 1.)(h), m.lm_head(h))
    trajectories = []
    for control in (False, True):
        model = base.Adapter(32) if control else ad
        if control:
            nn.init.zeros_(model.net[-1].weight)
        z = predicted_logits(m, h, model, 1., 80, control)/.6
        loss, _, _ = objective(clean, z, ids, prob, cost, .25)
        opt = torch.optim.SGD(model.parameters(), lr=.2)
        loss.backward()
        opt.step()
        z2 = predicted_logits(m, h, model, 1., 80, control)/.6
        newloss, _, risk = objective(clean, z2, ids, prob, cost, .25)
        require(newloss.item() < loss.item() and risk.item() < 0, "Wrong adapter update sign")
        trajectories.append(newloss.item())
    assert all(torch.equal(x, old) for x, old in zip(frozen,m.parameters()))
    assert all(torch.equal(x, old) for x, old in zip(proxy_before,proxy.parameters()))
    # Exercise training row alignment, a real LoRA-adapted proxy and cached generation.
    stored = [dict(id=i, p=p, y=y, correct=True, capped=False) for i in range(8)]
    mini = dict(config=dict(epochs=2,seed=4), fitA=stored,
                fitB=[dict(d, y=[9]+y[1:]) for d in stored], calibration=stored[:2],
                splits=dict(fit=[dict(id=i,question=str(i)) for i in range(8)]))
    tok = SimpleNamespace(encode=lambda *a,**k:p, decode=lambda *a,**k:"demo",
                          eos_token_id=2, pad_token_id=0)
    attempts(base, proxy, tok, mini["splits"]["fit"][:2], 2, .6, lambda *_: 0)
    costs, stats = cache_scores(base, m, proxy, tok, mini, dirs)
    args = SimpleNamespace(control=False, strength=.25)
    hist = train_adapter(base, m, mini, costs, args, ad)
    assert len(hist) == len(costs) == 16
    c = calibrate(base, m, ad, mini, args)
    assert 0 < c["kl"] <= base.a.kl+1e-6
    m.lm_head = AdaptedHead(m.lm_head, ad, c["scale"])
    assert len(base.decode(m,[p,p[:-1]],0,{2},10)) == 2
    print("CPU SELF-TEST PASSED. Both residuals reduced the local objective.", trajectories)
    print("Random tiny Qwen2 weights. No evidence on downstream student accuracy.")


if __name__ == "__main__":
    original = read_base(opt.self_test)
    try:
        if opt.self_test:
            smoke(original)
        else:
            run(original, archive, opt)
    except original.Timeout:
        print("Soft limit reached. Re-run with unchanged settings to reuse completed phases. Stop the instance.")
        raise SystemExit(75)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
