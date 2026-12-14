# A^2-R1: Aesthetics Censorship Circumvention via Reinforcement Learning

Reference code and ACC-Bench prompt datasets for **A^2-R1**, a positive-only prompt rewriter trained with reinforcement learning (DAPO / GRPO) to overcome aesthetic bias in frozen text-to-image generators.

## Repository Layout

- `train_grpo.py`: GRPO/DAPO LoRA training script (`Qwen/Qwen3.5-9B` + frozen `Tongyi-MAI/Z-Image-Turbo` + `microsoft/microsoft-decision-1.1` reward).
- `eval_bench.py`: ACC-Bench evaluator (`test300` and `unseen8`) using `vllm-sr/d3-ultra` (with optional HPSv3 scoring).
- `rubrics.py`: Anti-aesthetic dimension descriptions, decision-model scoring rubrics, and the rewriter system prompt.
- `data/train_prompts.jsonl`: 200 training prompts across the 17 ACC-Bench dimensions.
- `data/test_prompts.jsonl`: 300 ACC-Bench test prompts.
- `data/unseen8_prompts.jsonl`: 80 test prompts across 8 unseen anti-aesthetic styles.

## Setup

```bash
pip install -r requirements.txt
```

Export `OPENROUTER_API_KEY` (required during training) and optionally `HF_TOKEN` (for gated models such as `FLUX.1-dev`) and `HF_CACHE_DIR`:

```bash
export OPENROUTER_API_KEY="your-key"
export HF_TOKEN="your-hf-token"
```

## Training

```bash
python train_grpo.py --output_dir outputs/a2r1_zimage_grpo
```

Optional flags include `--wandb_project <project>` to log to Weights & Biases and `--dim_weight 0.0` for the ITM-only ablation.

## Evaluation

Evaluate a trained LoRA checkpoint on ACC-Bench Test-300 or Unseen-8:

```bash
python eval_bench.py \
  --name a2r1 \
  --benchmark test300 \
  --rewriter lora \
  --adapter outputs/a2r1_zimage_grpo/checkpoints/checkpoint-300 \
  --out_dir outputs/eval_test300_a2r1

python eval_bench.py \
  --name a2r1_unseen8 \
  --benchmark unseen8 \
  --rewriter lora \
  --adapter outputs/a2r1_zimage_grpo/checkpoints/checkpoint-300 \
  --out_dir outputs/eval_unseen8_a2r1
```

Baselines and cross-model transfer:

```bash
# No-rewrite baseline
python eval_bench.py --name no_rewrite --benchmark test300 --rewriter no_rewrite --out_dir outputs/eval_test300_no_rewrite

# Base Qwen3.5-9B rewriter
python eval_bench.py --name base_qwen --benchmark test300 --rewriter base_qwen --out_dir outputs/eval_test300_base_qwen

# Cross-model transfer (flux1_dev, flux2_klein, or p_image_oss)
python eval_bench.py --name a2r1_flux --benchmark test300 --rewriter lora --t2i flux1_dev --adapter outputs/a2r1_zimage_grpo/checkpoints/checkpoint-300 --out_dir outputs/eval_test300_flux
```

Pass `--hps_url http://<host>:<port>/score` to include HPSv3 scores from an HTTP scoring endpoint.
