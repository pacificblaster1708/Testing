# What do students learn from a reasoning teacher?

**Run [seven.py](seven.py) for the current GSM8K experiment.** It compares one teacher and three students before and after full-parameter supervised fine-tuning (SFT). The older adapter scripts and ZIP archives are separate experiments. You can ignore them.

## Run on Lightning or another Linux GPU machine

Use one BF16-capable NVIDIA GPU. An A100 80 GB is the intended target. The scoring stage loads all seven model states together. The CPU smoke test passed. GPU runtime, peak memory and disk use are unmeasured. Use persistent storage for the checkout, model cache and outputs.

For a fresh machine, run `git clone https://github.com/pacificblaster1708/Testing.git ~/Testing` once. Then run the following in a terminal.

```bash
cd ~/Testing
git pull --ff-only origin main
python -m pip install uv
uv venv --python 3.11 .seven
source .seven/bin/activate
uv pip install vllm==0.11.0 transformers==4.56.2
python seven.py --plan
python seven.py --self-test
```

### Check the pipeline before paying for a full run

```bash
python -u seven.py --pilot
```

This uses the first 16 training and 16 test questions and writes to `seven_pilot/`. Check `timing.jsonl`, `summary.json` and disk use with `du -sh seven_pilot`. The pilot checks the pipeline and gives a rough sense of cost. Its accuracy estimates are too noisy to draw conclusions.

### Run all questions

```bash
python -u seven.py
```

The full run writes to `seven_all/`. It downloads the data and model weights automatically. It generates 61,544 responses, each capped at 4,096 **new** tokens plus space for the prompt. Responses can end earlier. Token-level files can grow to hundreds of GB. Keep the output directories and model cache out of Git.

To resume after an interruption, return to `~/Testing`, run `source .seven/bin/activate` and repeat the same command. Keep the script, settings, model cache paths and output directory unchanged. Generation and scoring resume by completed block. Training checkpoints are saved every 250 optimizer steps, so some work may repeat. Use `--out another_directory` to start a separate run.

## Experiment design

| Checkpoint | Original state | After SFT |
| --- | --- | --- |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-7B | `teacher` | Frozen |
| Qwen/Qwen2.5-1.5B | `base` | `base_sft` |
| Qwen/Qwen2.5-1.5B-Instruct | `instruct` | `instruct_sft` |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | `reason` | `reason_sft` |

1. Generate one greedy response per question for each original model. The base model uses a plain prompt. Chat models use their own templates.
2. Train each student on the same 7,473 teacher responses from the training split, including incorrect and length-capped responses. Only completion tokens contribute to the loss. Each response has equal weight. Full SFT uses two epochs, AdamW, learning rate `1e-5` and an effective batch of eight. No adapters or RL are involved.
3. Generate responses for all three trained students. Score all seven states on all 8,792 questions. Use the **1,319 held-out test questions** to measure generalization. Keep training-set accuracy separate.

## Read the results

Start with this command after the full run. It rebuilds the reports from the saved results without running the models again. Add `--pilot` for the smaller run.

```bash
python seven.py --report
```

| File inside the output directory | Contents |
| --- | --- |
| `summary.json` | Accuracy, unparsed answers, conflicting answers, length caps, response lengths and mean token statistics by split, state and scoring track |
| `paired.jsonl` | Per-question changes for each student, calculated as after SFT minus before SFT |
| `rows.json` | Questions, reference answers and split IDs |
| `<state>/gen_*.json` | Generated text, prompt and completion token IDs, extracted answer and grading flags |
| `scores/*.npz` | Token-level NumPy arrays, grouped by block, scoring track and model state |
| `scores/*.json` | Per-question averages over completion tokens |
| `timing.jsonl` | Elapsed seconds for completed stages |

### Which scores should I compare?

- **native** scores each model's own generation. Use it to inspect confidence, repetition and length. The models may have generated different words at the same position.
- **teacher_text** gives every model the same plain prompt and teacher response. Use this track to compare how SFT changes the probability of each teacher token.
- **gold** gives every model the same plain prompt and GSM8K reference solution. Use it to check whether changes also appear on independently written solutions.

The two shared tracks normalize over 151,643 common token IDs, excluding model-specific special tokens. They report both KL directions, Jensen–Shannon divergence, total variation and top-token agreement against the teacher. Entropy and divergences use natural logs unless marked as bits. A lower KL means closer predictions on those prefixes. Check held-out accuracy separately before drawing conclusions about reasoning.

### Inspect the first teacher completion token

```python
import numpy as np

with np.load("seven_all/scores/00000_native_teacher.npz") as d:
    i = np.flatnonzero((d["row"] == 0) & (d["rel"] == 0))[0]
    print("Observed token ID", d["token"][i])
    print("Entropy in bits", d["entropy_bits"][i])
    print("Top 50 token IDs", d["top_id"][i])
    print("Top 50 probabilities", d["top_prob"][i])
    print("Probability outside the top 50", d["tail_mass"][i])
```

`row` indexes `rows.json`. Negative `rel` values indicate prompt tokens. The first prompt token has no preceding context and is omitted. Files store the observed token and top 50 candidates with logits, log probabilities and probabilities. Full vocabulary tensors are discarded after scoring.

Accuracy uses the first recognized numeric answer with priority given to a `####` line, then a boxed answer, then a standalone numeric response. Unparsed answers count as incorrect. Inspect the unparsed, conflict and cap rates alongside accuracy, especially for the base student.
