# Training Guide

This guide explains **how Quintessa's models were trained** and gives exact commands to reproduce every stage:

1. **Base Backbone (`v35_best.pt`)** — `TreeAwarePrefixTransformer` trained on `python_core` AST synthesis (supervised warm-start + batched RLVR self-play).
2. **Domain Cartridge Adapters (`checkpoints/adapters/*.pt`)** — ~5.22 MB LoRA adapters trained on top of the frozen base backbone for any cartridge (`python_algo`, `intel_8080`, `atmega328p`, or your own).
3. **Router / Translator (`quintessa-router:1.5b`)** — `Qwen2.5-Coder-1.5B-Instruct` fine-tuned with `bf16` LoRA (or 4-bit QLoRA on Colab T4) on verifier-backed symbolic spec data.

> **Environment tip:** Always run commands using the project `.venv` interpreter. On Windows PowerShell use `.\.venv\Scripts\python.exe`. All training scripts save checkpoints atomically (`*.tmp` → `os.replace`) and support `--resume`.

---

## Stage 0: Historical Foundation (`v1` / `v2` Symbolic Integration)

Quintessa began as a symbolic integration engine (`env/` + `data/`) using the same `TreeAwarePrefixTransformer` + typed `Choice`/`Score` heads + P-UCB MCTS loop, verified by SymPy differentiation.
- Configs are preserved in `configs/v1_integration.yaml` (`d_model=256`, `n_layers=6`, `vocab_size=39`, `num_rules=18`) and `configs/v2_integration.yaml` (`vocab_size=43`, `num_rules=22`).
- Scripts: `scripts/train_supervised.py` and `scripts/train_selfplay.py`.

---

## Stage 1: Base Backbone (`python_core`, `configs/v3_synthesis.yaml`)

The shared frozen backbone used in v4.x is scaled up to:
- `d_model=512`, `n_heads=8`, `n_layers=8`, `d_ff=2048`, `max_seq_len=384`, `max_depth=32`, `dropout=0.1`
- `vocab_size=72`, `num_rules=28`
- Optimizer settings: `batch_size=64`, `lr=2.0e-4`, `weight_decay=1.0e-2`, `score_loss_weight=1.0`, `value_discount=0.92`, `grad_clip=1.0`

### 1a. Generate Supervised Trajectories (CPU)
Uses `scripts/generate_code_data.py` to generate verified `CodeTrajectoryRecord`s across Tiers 1–3 (plus optional procedural problems).

```powershell
.\.venv\Scripts\python.exe scripts/generate_code_data.py `
    --out data/code_supervised_buffer.jsonl `
    --problems-per-tier 150 `
    --procedural-count 200 `
    --seed 42
```

### 1b. Supervised Warm-Start (AMP-enabled)
Trains `QuintessaSystemOne` with `AdamW`, cosine annealing, label smoothing (`0.05`), and mixed precision.

```powershell
.\.venv\Scripts\python.exe scripts/train_code_supervised.py `
    --config configs/v3_synthesis.yaml `
    --ckpt-dir checkpoints/v3_supervised `
    --buffer data/code_supervised_buffer.jsonl `
    --epochs 25 `
    --batch-size 64 `
    --device cuda --amp-dtype bf16
```

To resume an interrupted run, add `--resume`.

### 1c. Batched RLVR Self-Play
`scripts/train_code_selfplay.py` runs batched MCTS self-play with strict verification rewards, soft partial-credit scoring, and **prioritized novel replay** (`build_prioritized_sample_weights` ensures novel trajectories receive `novel_batch_ratio` mass in training batches).

```powershell
.\.venv\Scripts\python.exe scripts/train_code_selfplay.py `
    --config configs/v3_synthesis.yaml `
    --ckpt-dir checkpoints/v3_selfplay `
    --device cuda --amp-dtype bf16
```

Check exact self-play flags anytime with `.\.venv\Scripts\python.exe scripts/train_code_selfplay.py --help`.

---

## Stage 2: Training a LoRA `CartridgeAdapter`

Once you have a base backbone checkpoint (e.g., `checkpoints/v35_best.pt`), you can train a compact adapter for **any** registered cartridge using `scripts/train_adapter.py`.

Only the adapter parameters are trainable:
- Domain `token_embedding`
- Domain `choice_head` and `score_head`
- `LoRALinear` matrices (`lora_A`, `lora_B`) on every layer's `out_proj`, `linear1`, and `linear2`

The base backbone stays **100% frozen**.

### Example: Train `intel_8080`, `python_algo`, or `atmega328p`
```powershell
.\.venv\Scripts\python.exe scripts/train_adapter.py `
    --config configs/v3_synthesis.yaml `
    --base-ckpt checkpoints/v35_best.pt `
    --cartridge intel_8080 `
    --out-adapter checkpoints/adapters/intel_8080.pt `
    --num-problems 200 `
    --epochs 5 `
    --batch-size 32 `
    --lr 1e-3 `
    --rank 16 --alpha 32 --dropout 0.05 `
    --device cuda --amp-dtype bf16
```

### Useful Flags
| Flag | Purpose |
|---|---|
| `--blank-core` | Ablation mode: freezes a randomly initialized backbone instead of loading `--base-ckpt` to measure cross-domain transfer. |
| `--exclude-tasks a,b` | Hold out specific task names for OOD evaluation (e.g. supported for `python_algo` and other generators). |
| `--resume <path>` | Resume training from an existing adapter checkpoint. |
| `--rank` / `--alpha` | LoRA rank and scaling factor (default `16` / `32`). |
| `--out-adapter <path>` | Output checkpoint path (defaults to `checkpoints/adapters/<cartridge>.pt`). |

---

## Stage 3: Training `quintessa-router:1.5b` (Pass 1 & Pass 3)

The router LLM translates natural-language prompts into **zero-math symbolic JSON specs** (Pass 1) and writes short grounded explanations (Pass 3).

### How It Was Trained (v4.4 Results)
- Base model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- Method: Native `bf16` LoRA (`load_in_4bit: false`) on RTX 3060 Ti 8 GB (`rank=16`, `alpha=32`, `dropout=0.05`, **1.18% trainable params**)
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- Dataset: **4,800** verifier-backed SFT rows (`85.6%` zero-math symbolic Pass-1 specs)
  - `1000` per cartridge × 4 cartridges + `400` out-of-scope refusals + `400` Pass-3 narrations
- Effective batch size: `2 × 8 grad_accum = 16`
- Training result: **120 optimizer steps**, `val_loss = 0.1041` (down from `0.3456`)
- Held-out `val.jsonl` (20 unseen prompts): **20/20 JSON validity**, **20/20 routing accuracy**, **20/20 `parse_spec()` pass**, **16/16 zero-math symbolic specs** (4/4 `none` refusals clean)
- Quantized export: `Q4_K_M`, **986 MB** in Ollama (`~210 ms` warm latency)

### 3a. Generate Verifier-Backed SFT Data (Pure Python, CPU)
Every generated Pass-1 JSON target is strictly validated against **both** `scripts.ollama_bridge.parse_extracted_spec` and the target cartridge's `parse_spec()`.

```powershell
.\.venv\Scripts\python.exe scripts/generate_translator_data.py `
    --train-out data/translator_sft_train.jsonl `
    --val-out data/translator_sft_val.jsonl `
    --num-per-cartridge 1000 `
    --num-oos 400 `
    --num-pass3 400 `
    --val-fraction 0.1 `
    --seed 42
```

### 3b. Fine-Tune with LoRA (`bf16` Local) or QLoRA (4-bit Colab T4)
All hyperparameters live in `configs/translator_qlora.yaml`:

```powershell
# Local RTX 3060 Ti (8 GB, native bf16 LoRA)
.\.venv\Scripts\python.exe scripts/train_translator_qlora.py `
    --config configs/translator_qlora.yaml `
    --merge-out checkpoints/translator_merged

# Colab T4 (4-bit QLoRA, requires bitsandbytes)
python scripts/train_translator_qlora.py `
    --config configs/translator_qlora.yaml `
    --load-in-4bit `
    --merge-out checkpoints/translator_merged
```

Use `--max-steps <N>` for quick smoke runs, `--resume <dir>` to continue from an interrupted run, and `--write-modelfile-only` to regenerate `checkpoints/Modelfile.quintessa-router` for Ollama import.

### Windows & Ollama Export Gotchas (Already Handled in Script)
1. **`liger-kernels` / `triton` on Windows:** `transformers` v5 may try to import Linux-only `triton`. The script passes `use_kernels=False` so native PyTorch SDPA/CUDA kernels run cleanly.
2. **`rope_theta` mismatch in Ollama:** `transformers` v5 nests `rope_theta` inside `rope_parameters` and renames `torch_dtype` → `dtype`. The export step injects top-level `rope_theta` and `torch_dtype` into `config.json` so Ollama loads RoPE correctly.

---

## 5. Quintessa v5.0 (~100.8M Multi-Domain Backbone) Pretraining

`configs/v5_multidomain.yaml` scales the shared `TreeAwarePrefixTransformer` backbone to `d_model=768`, `d_ff=3072`, `n_layers=14`, `n_heads=12`, `max_seq_len=1024` (**`100,829,184`** shared backbone params; **`100,884,480`** total incl. default `token_emb`).

```powershell
# 1. Generate 5-cartridge JSONL shards locally on CPU (zero PyTorch / GPU burn)
.\.venv\Scripts\python.exe -u scripts/generate_multidomain_data.py `
    --out-dir data/v5_multidomain `
    --problems-per-cartridge 2000 `
    --exclude-python-core-tasks "sum_of_squares,clamp_nonnegative,even_index_sum" `
    --exclude-python-algo-tasks "has_pair_with_sum,filter_greater_than_k" `
    --seed 42
```

```bash
# 2. Co-train shared backbone + isolated per-cartridge CartridgeHeadPacks on Colab (L4/G4)
python -u scripts/train_multidomain_core.py \
    --config configs/v5_multidomain.yaml \
    --data-dir data/v5_multidomain \
    --ckpt-dir checkpoints/v5_run \
    --epochs 20 --batch-size 32 --grad-accum-steps 2 \
    --device cuda --amp-dtype bf16
```

Outputs atomically: `latest.pt`, `best.pt`, frozen-ready `v5_core.pt`, and per-cartridge `adapters/v5_<cartridge>.pt` (exact identity zero-init LoRA adapters directly loadable by `LocalSolver --adapter-prefix v5_`).

---

## 6. Quintessa v5.2 Cartridge-Agnostic RLVR Adapter Trainer

`scripts/train_adapter_rlvr.py` keeps `v5_core.pt` bit-for-bit frozen (SHA-256 verified every iteration) and runs MCTS exploration + prioritized replay strictly on a `CartridgeAdapter`:

```bash
python -u scripts/train_adapter_rlvr.py \
    --config configs/v5_multidomain.yaml \
    --base-ckpt checkpoints/v5_core.pt \
    --cartridge python_algo \
    --init-adapter checkpoints/adapters/v5_python_algo.pt \
    --out-adapter checkpoints/adapters/v5_python_algo_rlvr.pt \
    --work-dir checkpoints/rlvr_python_algo_v5 \
    --iterations 8 --problems-per-iter 40 --simulations 512 --mcts-batch-size 16 \
    --prior-temp 1.6 --min-prior-prob 0.03 --c-puct 2.6 \
    --dirichlet-epsilon 0.35 --rollout-depth 8 --rollout-temp 1.1 \
    --train-epochs-per-iter 3 --lr 3e-4 --label-smoothing 0.05 \
    --novel-weight 3.0 --neg-ratio 0.25 \
    --discovery-tasks "has_pair_with_sum,filter_greater_than_k" \
    --device cuda --amp-dtype bf16 --seed 42
```

- Unlabeled `--discovery-tasks` are stripped of `reference_code` / `reference_actions` (zero teacher ASTs).
- Failed/partial states enter a value-only negative buffer (`policy_enabled=False`, completely masked out of policy loss).
- On a local RTX 3060 Ti, 1 iteration with `40 problems × 512 sims × rollout_depth=8` took **`1043.8s`** (~17.4 min), so full 8-iteration sweeps are recommended on Colab L4 (or with reduced `--rollout-depth` / `--simulations`).
