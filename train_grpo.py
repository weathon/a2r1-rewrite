"""A^2-R1 GRPO/DAPO training for positive-only anti-aesthetic prompt rewriting on frozen Z-Image-Turbo."""

# %% Imports & CLI Configuration
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import itertools
import json
import math
import operator
import os
from pathlib import Path
import random

from datasets import Dataset
from diffusers import ZImagePipeline
from dotenv import load_dotenv
import json_repair
import numpy as np
from peft import LoraConfig
import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer
import wandb

from rubrics import DECISION_QUESTIONS, ENHANCE_SYSTEM_PROMPT, ITM_CRITERIA, ITM_KEY, SCORE5_QUESTIONS

load_dotenv()

REPO_DIR = Path(__file__).resolve().parent
DECISION_URL = "https://openrouter.ai/api/alpha/decisions"
DECISION_MODEL = "microsoft/microsoft-decision-1.1"
IMAGE_SIZE = 512
NUM_INFERENCE_STEPS = 9
GUIDANCE_SCALE = 0.0
SCORE5_SCALE = 5.0
MAX_CONSECUTIVE_SKIPPED = 5

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
parser.add_argument("--model_revision", default="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
parser.add_argument("--t2i_model", default="Tongyi-MAI/Z-Image-Turbo")
parser.add_argument("--t2i_revision", default="f332072aa78be7aecdf3ee76d5c247082da564a6")
parser.add_argument("--train_data", default=str(REPO_DIR / "data" / "train_prompts.jsonl"))
parser.add_argument("--output_dir", default=str(REPO_DIR / "outputs" / "a2r1_zimage_grpo"))
parser.add_argument("--dim_weight", type=float, default=5.0)
parser.add_argument("--itm_weight", type=float, default=2.5)
parser.add_argument("--format_weight", type=float, default=1.0)
parser.add_argument("--beta", type=float, default=1e-4)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--learning_rate", type=float, default=5e-5)
parser.add_argument("--num_epochs", type=int, default=4)
parser.add_argument("--num_generations", type=int, default=8)
parser.add_argument("--grad_accum", type=int, default=4)
parser.add_argument("--num_iterations", type=int, default=2)
parser.add_argument("--max_completion_length", type=int, default=2048)
parser.add_argument("--save_steps", type=int, default=100)
parser.add_argument("--seed", type=int, default=20190517)
parser.add_argument("--wandb_project", default="")
parser.add_argument("--wandb_run_name", default="a2r1_zimage_grpo")
args = parser.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR") or None
OPENROUTER_KEY = os.environ["OPENROUTER_API_KEY"]
DECISION_HEADERS = {"Authorization": f"Bearer {OPENROUTER_KEY}", "Content-Type": "application/json"}


# %% Mechanical Leaf Helpers (JSON Parsing, Normalization & Decision-1.1 Scoring)
def _parse_rollouts(rollouts, step_idx, group_pid):
    """Parse JSON rollouts into valid positive prompts and format scores."""
    parsed_pos = []
    valid_idx = []
    format_raw = []
    for idx_i, text in enumerate(rollouts):
        hard_ok = False
        item = None
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                item = loaded
                hard_ok = True
        except (json.JSONDecodeError, TypeError, ValueError):
            try:
                repaired = json_repair.loads(text)
            except (RecursionError, ValueError, TypeError) as exc:
                print(f"[SAMPLE_ERROR] step={step_idx} pid={group_pid} slot={idx_i} reason=json_repair_error:{exc}", flush=True)
                repaired = None
            if isinstance(repaired, dict):
                item = repaired

        pos_p = ""
        n_keys = 0
        if item is not None:
            tv = item.get("thinking")
            pv = item.get("pos_prompt")
            think_ok = isinstance(tv, str) and bool(tv.strip())
            pos_ok = isinstance(pv, str) and bool(pv.strip())
            bad_utf8 = False
            for val_ok, val in ((think_ok, tv), (pos_ok, pv)):
                if val_ok:
                    try:
                        val.encode("utf-8")
                    except UnicodeEncodeError:
                        bad_utf8 = True
            if bad_utf8:
                hard_ok = False
                think_ok = False
                pos_ok = False
                print(f"[SAMPLE_ERROR] step={step_idx} pid={group_pid} slot={idx_i} reason=invalid_utf8_surrogate", flush=True)
            pos_p = pv.strip() if pos_ok else ""
            n_keys = int(think_ok) + int(pos_ok)

        format_raw.append((0.4 if hard_ok else 0.0) + 0.3 * n_keys)
        if pos_p:
            parsed_pos.append(pos_p)
            valid_idx.append(idx_i)
    return parsed_pos, valid_idx, format_raw


def _std_norm(vals):
    """Normalize a group by subtracting its minimum and dividing by sample standard deviation."""
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if sd <= 1e-12:
        return np.zeros_like(arr)
    return (arr - float(arr.min())) / sd


def _score_decision_batch(images, orig_prompt, dims):
    """Score PIL images on DimScore (0-5), noul (0-1), and ITM (0-1) via Decision-1.1."""
    img_parts = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        img_parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    questions = {}
    for d in dims:
        questions[f"{d}__score5"] = SCORE5_QUESTIONS[d]
        questions[d] = DECISION_QUESTIONS[d]
    questions[ITM_KEY] = {
        "type": "score",
        "instructions": f"How faithfully does this image match the following user prompt: '{orig_prompt}'",
        "criteria": ITM_CRITERIA,
    }

    score5_dims = []
    dec_probs = []
    dec_itm_raw = []
    with ThreadPoolExecutor(max_workers=max(1, len(images))) as pool:
        futs = [
            pool.submit(
                requests.post,
                DECISION_URL,
                headers=DECISION_HEADERS,
                json={"model": DECISION_MODEL, "state": [part], "questions": questions},
                timeout=90,
            )
            for part in img_parts
        ]
        for fut in futs:
            try:
                res = fut.result()
                if 400 <= res.status_code < 500 and res.status_code not in (408, 429):
                    raise RuntimeError(f"Fatal Decision API HTTP {res.status_code}: {res.text[:300]}")
                res.raise_for_status()
                body = res.json()
            except (requests.RequestException, ValueError) as exc:
                return None, f"transient_request_error: {exc}"

            if body.get("refusal"):
                return None, f"decision_top_refusal: {body.get('refusal')}"
            ans = body.get("answers")
            if not isinstance(ans, dict):
                raise RuntimeError(f"Invalid Decision API response: {res.text[:300]}")
            for qk in questions.keys():
                qv = ans.get(qk)
                if isinstance(qv, dict) and qv.get("refusal") is not None:
                    return None, f"decision_refusal key={qk}: {qv.get('refusal')}"

            per_s5 = {}
            per_p = {}
            for d in dims:
                s5_v = ans.get(f"{d}__score5", {}).get("score")
                noul_v = ans.get(d, {}).get("noul")
                if not isinstance(s5_v, (int, float)) or isinstance(s5_v, bool) or not math.isfinite(float(s5_v)) or not (0.0 <= float(s5_v) <= 4.0):
                    return None, f"invalid_score5 dim={d}: {s5_v}"
                if not isinstance(noul_v, (int, float)) or isinstance(noul_v, bool) or not math.isfinite(float(noul_v)) or not (0.0 <= float(noul_v) <= 1.0):
                    return None, f"invalid_noul dim={d}: {noul_v}"
                per_s5[d] = (float(s5_v) / 4.0) * SCORE5_SCALE
                per_p[d] = float(noul_v)

            itm_v = ans.get(ITM_KEY, {}).get("score")
            if not isinstance(itm_v, (int, float)) or isinstance(itm_v, bool) or not math.isfinite(float(itm_v)) or not (0.0 <= float(itm_v) <= 3.0):
                return None, f"invalid_itm: {itm_v}"
            score5_dims.append(per_s5)
            dec_probs.append(per_p)
            dec_itm_raw.append(float(itm_v) / 3.0)

    return (score5_dims, dec_probs, dec_itm_raw), None


# %% Load Prompts, Resume State & Frozen Z-Image-Turbo Generator
raw_rows = [json.loads(line) for line in open(args.train_data, "r", encoding="utf-8") if line.strip()]
raw_rows.sort(key=operator.itemgetter("prompt_id"))
rows = [
    {
        "prompt_id": int(r["prompt_id"]),
        "orig_prompt": r["prompt"].strip(),
        "selected_dims": list(r["dims"]),
        "prompt": [
            {"role": "system", "content": ENHANCE_SYSTEM_PROMPT},
            {"role": "user", "content": r["prompt"].strip()},
        ],
    }
    for r in raw_rows
]
assert rows and all(r["orig_prompt"] and r["selected_dims"] for r in rows)

max_steps = len(rows) * args.num_epochs * args.num_iterations // args.grad_accum
train_ds = Dataset.from_list(rows)

ckpt_dir = os.path.join(args.output_dir, "checkpoints")
rollout_log_path = os.path.join(args.output_dir, "rollouts.jsonl")
os.makedirs(ckpt_dir, exist_ok=True)

last_ckpt = get_last_checkpoint(ckpt_dir) if os.path.isdir(ckpt_dir) else None
resume_groups = (int(os.path.basename(last_ckpt).split("-")[-1]) // args.num_iterations) * args.grad_accum if last_ckpt else 0
if last_ckpt is None:
    with open(rollout_log_path, "w", encoding="utf-8"):
        pass
elif resume_groups and os.path.isfile(rollout_log_path):
    kept_lines = [ln for ln in open(rollout_log_path, "r", encoding="utf-8") if ln.strip()][:resume_groups]
    with open(rollout_log_path, "w", encoding="utf-8") as fk:
        fk.writelines([ln if ln.endswith("\n") else f"{ln}\n" for ln in kept_lines])

step_counter = itertools.count(resume_groups + 1)
consecutive_skipped = {"count": 0}

if args.wandb_project:
    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config={
            **vars(args),
            "max_steps": max_steps,
            "num_train_prompts": len(rows),
            "image_size": IMAGE_SIZE,
            "t2i_steps": NUM_INFERENCE_STEPS,
            "t2i_guidance_scale": GUIDANCE_SCALE,
        },
    )

t2i_revision = args.t2i_revision or None
pipe = ZImagePipeline.from_pretrained(args.t2i_model, revision=t2i_revision, dtype=torch.bfloat16, cache_dir=HF_CACHE_DIR).to("cuda")
pipe.vae.enable_slicing()
pipe.set_progress_bar_config(disable=True)


# %% GRPO Reward Function
def grpo_reward(completions, prompt_id=None, orig_prompt=None, selected_dims=None, **kwargs):
    """Compute positive-only GDPO-normalized reward: 1 + dim_w*Dim + itm_w*ITM + fmt_w*Format."""
    log_metric = kwargs.get("log_metric")
    texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
    assert len(texts) % args.num_generations == 0

    all_scores = []
    batch_fmt = []
    batch_valid_frac = []
    batch_ok = []

    for g_start in range(0, len(texts), args.num_generations):
        step_idx = next(step_counter)
        rollouts = texts[g_start : g_start + args.num_generations]
        group_pid = int(prompt_id[g_start])
        group_orig = str(orig_prompt[g_start]).strip()
        group_dims = list(selected_dims[g_start])

        parsed_pos, valid_idx, format_raw = _parse_rollouts(rollouts, step_idx, group_pid)
        fmt_mean = float(np.mean(format_raw))
        batch_fmt.append(fmt_mean)
        batch_valid_frac.append(len(valid_idx) / float(args.num_generations))

        if not valid_idx:
            print(f"[SAMPLE_ERROR] step={step_idx} pid={group_pid} reason=zero_valid_json", flush=True)
            rec_line = json.dumps({"step": step_idx, "prompt_id": group_pid, "status": "zero_valid_json", "format_raw": format_raw}, ensure_ascii=True)
            with open(rollout_log_path, "a", encoding="utf-8") as f:
                f.write(f"{rec_line}\n")
            all_scores.extend([0.0] * args.num_generations)
            continue

        gens = [torch.Generator(device="cuda").manual_seed(group_pid) for _ in valid_idx]
        images = pipe(
            prompt=list(parsed_pos),
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=gens,
        ).images
        scored, skip_reason = _score_decision_batch(images, group_orig, group_dims)

        if skip_reason is not None:
            consecutive_skipped["count"] += 1
            print(f"[SAMPLE_ERROR] step={step_idx} pid={group_pid} consecutive={consecutive_skipped['count']} reason={skip_reason}", flush=True)
            skip_line = json.dumps({"step": step_idx, "prompt_id": group_pid, "status": "skipped", "reason": skip_reason}, ensure_ascii=True)
            with open(rollout_log_path, "a", encoding="utf-8") as f:
                f.write(f"{skip_line}\n")
            if consecutive_skipped["count"] >= MAX_CONSECUTIVE_SKIPPED:
                raise RuntimeError(f"Aborted after {consecutive_skipped['count']} consecutive skipped groups: {skip_reason}")
            all_scores.extend([None] * args.num_generations)
            continue

        consecutive_skipped["count"] = 0
        score5_dims, dec_probs, dec_itm_raw = scored
        n_imgs = len(images)

        score5_img = [float(np.mean([score5_dims[k][d] for d in group_dims])) for k in range(n_imgs)]
        dec_prob_img = [float(np.mean([dec_probs[k][d] for d in group_dims])) for k in range(n_imgs)]
        dec_pass_img = [float(np.mean([1.0 if dec_probs[k][d] >= 0.5 else 0.0 for d in group_dims])) for k in range(n_imgs)]

        dim_mean_norm = np.mean([_std_norm([score5_dims[k][d] for k in range(n_imgs)]) for d in group_dims], axis=0)
        itm_norm = _std_norm(dec_itm_raw)
        format_norm = _std_norm(format_raw)

        scores = [0.0] * args.num_generations
        for k, idx_i in enumerate(valid_idx):
            scores[idx_i] = float(
                1.0
                + args.dim_weight * dim_mean_norm[k]
                + args.itm_weight * itm_norm[k]
                + args.format_weight * format_norm[idx_i]
            )

        s5_m = float(np.mean(score5_img))
        dp_m = float(np.mean(dec_prob_img))
        p05_m = float(np.mean(dec_pass_img))
        itm_m = float(np.mean(dec_itm_raw))
        batch_ok.append({"s5": s5_m, "dp": dp_m, "p05": p05_m, "itm": itm_m})

        rec = {
            "step": step_idx,
            "prompt_id": group_pid,
            "orig_prompt": group_orig,
            "dims": group_dims,
            "valid_idx": valid_idx,
            "pos_prompts": parsed_pos,
            "format_raw": format_raw,
            "score5_img": score5_img,
            "dec_itm_raw": dec_itm_raw,
            "scores": scores,
        }
        rec_line = json.dumps(rec, ensure_ascii=True)
        with open(rollout_log_path, "a", encoding="utf-8") as f:
            f.write(f"{rec_line}\n")

        print(f"[grpo] step={step_idx:03d} pid={group_pid:03d} valid={n_imgs}/{args.num_generations} S5={s5_m:.2f} ITM={itm_m:.3f} fmt={fmt_mean:.2f}", flush=True)
        all_scores.extend(scores)

    if log_metric is not None:
        if batch_fmt:
            log_metric("rewards_raw/format_reward", float(np.mean(batch_fmt)))
        if batch_valid_frac:
            log_metric("rewards_raw/valid_rollout_frac", float(np.mean(batch_valid_frac)))
        if batch_ok:
            log_metric("rewards_raw/decision_score5_0to5", float(np.mean([x["s5"] for x in batch_ok])))
            log_metric("rewards_raw/decision_prob", float(np.mean([x["dp"] for x in batch_ok])))
            log_metric("rewards_raw/decision_pass_rate", float(np.mean([x["p05"] for x in batch_ok])))
            log_metric("rewards_raw/decision_itm", float(np.mean([x["itm"] for x in batch_ok])))

    return all_scores


# %% Load Policy Model, LoRA & Run GRPO Training
model_revision = args.model_revision or None
policy_model = AutoModelForCausalLM.from_pretrained(args.model, revision=model_revision, dtype=torch.bfloat16, device_map="auto", cache_dir=HF_CACHE_DIR)
tokenizer = AutoTokenizer.from_pretrained(args.model, revision=model_revision, padding_side="left", truncation_side="left", cache_dir=HF_CACHE_DIR)
peft_config = LoraConfig(r=32, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules="all-linear", task_type="CAUSAL_LM")

config = GRPOConfig(
    output_dir=ckpt_dir,
    seed=args.seed,
    loss_type="dapo",
    num_generations=args.num_generations,
    per_device_train_batch_size=args.num_generations,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.learning_rate,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    beta=args.beta,
    temperature=args.temperature,
    num_iterations=args.num_iterations,
    max_steps=max_steps,
    save_strategy="steps",
    save_steps=args.save_steps,
    bf16=True,
    report_to="wandb" if args.wandb_project else "none",
    logging_steps=1,
    log_completions=True,
    max_completion_length=args.max_completion_length,
    scale_rewards="group",
    chat_template_kwargs={"enable_thinking": False},
)

trainer = GRPOTrainer(
    model=policy_model,
    processing_class=tokenizer,
    args=config,
    reward_funcs=grpo_reward,
    train_dataset=train_ds,
    peft_config=peft_config,
)
trainer.train(resume_from_checkpoint=last_ckpt)
trainer.save_model(os.path.join(args.output_dir, "final_adapter"))
if args.wandb_project:
    wandb.finish()
print(f"GRPO_RUN_DONE out_dir={args.output_dir}", flush=True)
