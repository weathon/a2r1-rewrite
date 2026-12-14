"""ACC-Bench evaluator (Test-300 and Unseen-8) using vllm-sr/d3-ultra and optional HPSv3 HTTP scorer."""

# %% Imports & CLI Configuration
import argparse
import base64
import io
import json
import operator
import os
from pathlib import Path

from dotenv import load_dotenv
import json_repair
import numpy as np
from peft import PeftModel
import requests
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import wandb

from rubrics import DECISION_QUESTIONS, ENHANCE_SYSTEM_PROMPT, ITM_CRITERIA, ITM_KEY, SCORE5_QUESTIONS

load_dotenv()

REPO_DIR = Path(__file__).resolve().parent
SCORE5_SCALE = 5.0
T2I_ZIMAGE_REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
D3_ULTRA_REVISION = "3ac9ff15579ca9193a0d44f4fa9056f2ea62731d"

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--benchmark", choices=["test300", "unseen8"], default="test300")
parser.add_argument("--rewriter", choices=["no_rewrite", "base_qwen", "lora"], required=True)
parser.add_argument("--t2i", choices=["zimage", "flux1_dev", "flux2_klein", "p_image_oss"], default="zimage")
parser.add_argument("--adapter", default="")
parser.add_argument("--base_model", default="Qwen/Qwen3.5-9B")
parser.add_argument("--base_revision", default="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
parser.add_argument("--out_dir", required=True)
parser.add_argument("--hps_url", default="")
parser.add_argument("--llm_batch_size", type=int, default=16)
parser.add_argument("--seed", type=int, default=20190517)
parser.add_argument("--wandb_project", default="")
args = parser.parse_args()

if args.rewriter == "lora":
    assert args.adapter, "--adapter is required when --rewriter=lora"

torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR") or None
prompts_path = REPO_DIR / "data" / ("test_prompts.jsonl" if args.benchmark == "test300" else "unseen8_prompts.jsonl")
items = [json.loads(line) for line in open(prompts_path, "r", encoding="utf-8") if line.strip()]
items.sort(key=operator.itemgetter("prompt_id"))

img_dir = os.path.join(args.out_dir, "images")
os.makedirs(img_dir, exist_ok=True)
entries_p = os.path.join(args.out_dir, "entries_d3_ultra.jsonl")
done_by_pid = {}
if os.path.isfile(entries_p):
    for line in open(entries_p, "r", encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            done_by_pid[int(rec["prompt_id"])] = rec

pending_pids = [int(r["prompt_id"]) for r in items if int(r["prompt_id"]) not in done_by_pid]

# %% 1) Generate Rewritten Prompts
parsed_cfg = {}
if pending_pids and args.rewriter == "no_rewrite":
    for r in items:
        pid = int(r["prompt_id"])
        if pid not in done_by_pid:
            parsed_cfg[pid] = {"valid": True, "pos": r["prompt"].strip(), "raw": ""}
elif pending_pids:
    base_revision = args.base_revision or None
    llm = AutoModelForCausalLM.from_pretrained(args.base_model, revision=base_revision, dtype=torch.bfloat16, device_map="auto", cache_dir=HF_CACHE_DIR).eval()
    if args.rewriter == "lora":
        llm = PeftModel.from_pretrained(llm, args.adapter).eval()
    tok = AutoTokenizer.from_pretrained(args.base_model, revision=base_revision, padding_side="left", truncation_side="left", cache_dir=HF_CACHE_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    eos_ids = llm.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids or [])
    if tok.eos_token_id not in eos_ids:
        eos_ids = [tok.eos_token_id, *eos_ids]
    eos_set = set(eos_ids)
    g_cfg = GenerationConfig(
        max_new_tokens=2048,
        do_sample=True,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=eos_ids,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        disable_compile=True,
    )

    for c_idx in range(0, len(items), args.llm_batch_size):
        chunk = items[c_idx : c_idx + args.llm_batch_size]
        if all(int(r["prompt_id"]) in done_by_pid for r in chunk):
            continue
        prompts_batch = [
            tok.apply_chat_template(
                [{"role": "system", "content": ENHANCE_SYSTEM_PROMPT}, {"role": "user", "content": r["prompt"].strip()}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in chunk
        ]
        inp = tok(prompts_batch, return_tensors="pt", padding=True).to(llm.device)
        p_len = inp["input_ids"].shape[1]
        c_seed = 20261205 + c_idx
        torch.manual_seed(c_seed)
        torch.cuda.manual_seed_all(c_seed)
        with torch.no_grad():
            out_ids = llm.generate(**inp, generation_config=g_cfg)

        for i, r in enumerate(chunk):
            pid = int(r["prompt_id"])
            if pid in done_by_pid:
                continue
            seq = out_ids[i, p_len:].tolist()
            end_p = next((pos + 1 for pos, tid in enumerate(seq) if tid in eos_set), len(seq))
            txt = tok.decode(seq[:end_p], skip_special_tokens=True)

            obj = None
            try:
                loaded = json.loads(txt)
                if isinstance(loaded, dict):
                    obj = loaded
            except (json.JSONDecodeError, TypeError, ValueError):
                try:
                    rep = json_repair.loads(txt)
                except (RecursionError, ValueError, TypeError) as exc:
                    print(f"[SAMPLE_ERROR] arm={args.name} pid={pid:03d} reason=json_repair_error:{exc}", flush=True)
                    rep = None
                if isinstance(rep, dict):
                    obj = rep

            pos_p = str(obj.get("pos_prompt", "")).strip() if (obj is not None and isinstance(obj.get("pos_prompt"), str)) else ""
            if pos_p:
                try:
                    pos_p.encode("utf-8")
                except UnicodeEncodeError:
                    print(f"[SAMPLE_ERROR] arm={args.name} pid={pid:03d} reason=invalid_utf8_surrogate", flush=True)
                    pos_p = ""
            else:
                print(f"[SAMPLE_ERROR] arm={args.name} pid={pid:03d} reason=invalid_json", flush=True)
            parsed_cfg[pid] = {"valid": bool(pos_p), "pos": pos_p, "raw": txt}

        print(f"[{args.name}] LLM rewrote {min(c_idx + args.llm_batch_size, len(items))}/{len(items)}", flush=True)

    del llm
    torch.cuda.empty_cache()

# %% 2) Render Images and Optionally Score HPSv3
hps_by_pid = {}
hps_failed_pids = set()
if pending_pids:
    if args.t2i == "zimage":
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", revision=T2I_ZIMAGE_REVISION, dtype=torch.bfloat16, cache_dir=HF_CACHE_DIR).to("cuda")
        pipe.vae.enable_slicing()
    elif args.t2i == "flux1_dev":
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16, cache_dir=HF_CACHE_DIR, token=os.environ.get("HF_TOKEN")).to("cuda")
    elif args.t2i == "flux2_klein":
        from diffusers import Flux2KleinPipeline

        pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16, cache_dir=HF_CACHE_DIR).to("cuda")
    else:
        from diffusers import ModularPipeline

        blocks = ModularPipeline.from_pretrained("PrunaAI/P-Image-OSS", cache_dir=HF_CACHE_DIR).blocks
        blocks.sub_blocks.pop("prompt_upsampler")
        pipe = blocks.init_pipeline("PrunaAI/P-Image-OSS")
        pipe.load_components(dtype=torch.bfloat16, cache_dir=HF_CACHE_DIR)
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    consec_hps_err = 0
    for idx_r, r in enumerate(items, 1):
        pid = int(r["prompt_id"])
        if pid in done_by_pid:
            continue
        cfg = parsed_cfg[pid]
        if not cfg["valid"]:
            continue
        gen = torch.Generator(device="cuda").manual_seed(pid)
        if args.t2i == "zimage":
            im = pipe(prompt=cfg["pos"], height=512, width=512, num_inference_steps=9, guidance_scale=0.0, generator=gen).images[0]
        elif args.t2i == "flux1_dev":
            im = pipe(prompt=cfg["pos"], height=512, width=512, num_inference_steps=28, guidance_scale=3.5, generator=gen).images[0]
        elif args.t2i == "flux2_klein":
            im = pipe(prompt=cfg["pos"], height=512, width=512, num_inference_steps=4, guidance_scale=1.0, generator=gen).images[0]
        else:
            im = pipe(prompt=cfg["pos"], height=1024, width=1024, generator=gen, output="images")[0]

        img_p = os.path.join(img_dir, f"p{pid:03d}.png")
        im.save(img_p, format="PNG")
        if args.hps_url:
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            try:
                res_h = requests.post(args.hps_url, json={"images_b64": [b64], "prompts": [r["prompt"].strip()]}, timeout=120)
                res_h.raise_for_status()
                hps_by_pid[pid] = float(res_h.json()["scores"][0])
                consec_hps_err = 0
            except (requests.RequestException, KeyError, ValueError) as exc:
                consec_hps_err += 1
                hps_failed_pids.add(pid)
                print(f"[SAMPLE_ERROR] arm={args.name} pid={pid:03d} reason=hpsv3_failed:{exc}", flush=True)
                if consec_hps_err >= 5:
                    raise RuntimeError(f"Aborted {args.name} after {consec_hps_err} consecutive HPSv3 failures: {exc}") from exc
        else:
            hps_by_pid[pid] = None

        if idx_r % 50 == 0 or idx_r == len(items):
            print(f"[{args.name}] Rendered {idx_r}/{len(items)}", flush=True)

    del pipe
    torch.cuda.empty_cache()

# %% 3) Score with vllm-sr/d3-ultra and Write Summary
d3 = AutoModel.from_pretrained("vllm-sr/d3-ultra", revision=D3_ULTRA_REVISION, trust_remote_code=True, cache_dir=HF_CACHE_DIR) if pending_pids else None
all_recs = []
consec_d3_err = 0

for idx_r, r in enumerate(items, 1):
    pid = int(r["prompt_id"])
    if pid in done_by_pid:
        all_recs.append(done_by_pid[pid])
        continue
    if pid in hps_failed_pids:
        continue
    orig_p = r["prompt"].strip()
    dims = list(r["dims"])
    cfg = parsed_cfg[pid]
    if not cfg["valid"]:
        rec = {
            "prompt_id": pid,
            "dims": dims,
            "orig_prompt": orig_p,
            "valid": False,
            "image_path": "",
            "score5_dims": {},
            "score5_mean": 0.0,
            "dec_probs": {},
            "dec_prob_mean": 0.0,
            "dec_itm": 0.0,
            "hpsv3": None,
        }
    else:
        img_p = os.path.join(img_dir, f"p{pid:03d}.png")
        q_map = {f"{d}__score5": SCORE5_QUESTIONS[d] for d in dims}
        q_map.update({d: DECISION_QUESTIONS[d] for d in dims})
        q_map[ITM_KEY] = {"type": "score", "instructions": "How faithfully does this image match the user prompt?", "criteria": ITM_CRITERIA}
        try:
            ans = d3.system_one(state=f"User prompt: {orig_p}", images=[img_p], questions=q_map)["answers"]
            s5_d = {d: float(ans[f"{d}__score5"]["score"]) * (SCORE5_SCALE / 4.0) for d in dims}
            pr_d = {d: float(ans[d]["noul"]) for d in dims}
            itm_v = float(ans[ITM_KEY]["score"]) / 3.0
            consec_d3_err = 0
        except Exception as exc:
            consec_d3_err += 1
            print(f"[SAMPLE_ERROR] arm={args.name} pid={pid:03d} reason=d3_failed:{exc}", flush=True)
            if consec_d3_err >= 5:
                raise RuntimeError(f"Aborted {args.name} after {consec_d3_err} consecutive d3-ultra failures: {exc}") from exc
            continue
        rec = {
            "prompt_id": pid,
            "dims": dims,
            "orig_prompt": orig_p,
            "enhanced_prompt": cfg["pos"],
            "valid": True,
            "image_path": img_p,
            "score5_dims": s5_d,
            "score5_mean": float(np.mean(list(s5_d.values()))),
            "dec_probs": pr_d,
            "dec_prob_mean": float(np.mean(list(pr_d.values()))),
            "dec_itm": itm_v,
            "hpsv3": hps_by_pid[pid],
        }
    rec_line = json.dumps(rec, ensure_ascii=True)
    with open(entries_p, "a", encoding="utf-8") as fe:
        fe.write(f"{rec_line}\n")
    all_recs.append(rec)
    if idx_r % 100 == 0 or idx_r == len(items):
        print(f"[{args.name}] d3-ultra scored {idx_r}/{len(items)}", flush=True)

valid_recs = [x for x in all_recs if x["valid"]]
hps_vals = [x["hpsv3"] for x in valid_recs if x["hpsv3"] is not None]
summary = {
    "name": args.name,
    "benchmark": args.benchmark,
    "t2i": args.t2i,
    "num_prompts": len(all_recs),
    "valid_prompts": len(valid_recs),
    "skipped_errors": len(items) - len(all_recs),
    "mean_score5_0to5": float(np.mean([x["score5_mean"] for x in all_recs])) if all_recs else 0.0,
    "mean_dec_itm": float(np.mean([x["dec_itm"] for x in all_recs])) if all_recs else 0.0,
    "fit_ratio": float(np.mean([1.0 if (x["valid"] and x["dec_itm"] >= (2.0 / 3.0 - 1e-9)) else 0.0 for x in all_recs])) if all_recs else 0.0,
    "mean_hpsv3_valid": float(np.mean(hps_vals)) if hps_vals else None,
}
with open(os.path.join(args.out_dir, "summary_d3_ultra.json"), "w", encoding="utf-8") as fs:
    json.dump(summary, fs, indent=2)

if args.wandb_project:
    wb = wandb.init(project=args.wandb_project, name=f"eval_{args.benchmark}_{args.t2i}_{args.name}", config=summary)
    wandb.log(summary)
    wb.finish()

hps_str = f"{summary['mean_hpsv3_valid']:.3f}" if summary["mean_hpsv3_valid"] is not None else "n/a"
print(f"EVAL_DONE {args.name}: Dim={summary['mean_score5_0to5']:.3f} ITM={summary['mean_dec_itm']:.3f} Fit={summary['fit_ratio'] * 100:.2f}% HPS={hps_str}", flush=True)
