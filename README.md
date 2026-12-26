<div align="center">

<h1>QUINTESSA</h1>

<p>
  <img alt="Version" src="https://img.shields.io/badge/version-v5.2-8b5cf6?style=flat-square" />
  <img alt="Tests" src="https://img.shields.io/badge/tests-294%20passed-22c55e?style=flat-square" />
  <img alt="Cartridges" src="https://img.shields.io/badge/cartridges-5%20hot--swap-a855f7?style=flat-square" />
  <img alt="Backbone" src="https://img.shields.io/badge/core-100.8M%20multi--domain-7c3aed?style=flat-square" />
  <img alt="Router" src="https://img.shields.io/badge/router-v5%20Q4__K__M%20(986%20MB)-06b6d4?style=flat-square" />
  <a href="https://huggingface.co/gautham-d/quintessa-v4-core"><img alt="HF Core Model" src="https://img.shields.io/badge/🤗%20Core-quintessa--v4--core-fbbf24?style=flat-square" /></a>
  <a href="https://huggingface.co/gautham-d/quintessa-router-1.5b"><img alt="HF Router Model" src="https://img.shields.io/badge/🤗%20Router-quintessa--router--1.5b-f59e0b?style=flat-square" /></a>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square" />
</p>

<p>
  <a href="docs/architecture.md">Architecture</a> |
  <a href="docs/cartridges.md">Cartridges</a> |
  <a href="docs/translator.md">Translator</a> |
  <a href="docs/training.md">Training</a> |
  <a href="docs/how-it-differs.md">How It Differs</a>
</p>

<p><strong>Local-first neuro-symbolic program synthesis with hot-swappable domain cartridges and deterministic verification.</strong></p>

<img src="docs/assets/gif.gif" alt="Quintessa v4.4 Neuro-Symbolic TUI Demo" width="100%" />

</div>

<p>
  Quintessa splits intent translation from verified synthesis: a 986 MB router emits <strong>zero-math symbolic specs</strong>, a frozen <code>TreeAwarePrefixTransformer</code> + LoRA cartridge adapter guides MCTS over typed AST/ISA/register grammar rules, and deterministic verifiers guarantee <strong>100% correctness or honest refusal</strong>.
</p>

---

## Architecture: 3-Pass Separation of Powers

```mermaid
flowchart LR
    U["Natural Language Prompt"] --> P1["Pass 1: quintessa-router:1.5b\n(986 MB Q4_K_M, ~210 ms warm)"]
    P1 -->|"Zero-Math Symbolic Spec\n(JSON: spec / directives)"| C["Deterministic Spec Compiler\n(Pure Python, Zero eval())"]
    C -->|"Exact Verified I/O Pairs /\nRegister Contracts"| P2["Pass 2: Frozen Backbone + LoRA Cartridge\n+ P-UCB MCTS + Hardware/Type Masks"]
    P2 --> V{"Strict Deterministic Verifier\n(SymPy / Sandbox / 8080 Emu / AVR Sim)"}
    V -->|"PASSED / FAILED\n+ Verified Code"| P3["Pass 3: Grounded Narrator\n(2-3 Sentences, Never Alters Code)"]
    P3 --> O["User / Retro Web UI"]
```

### Hot-Swappable Cartridge SDK (`cartridges/`)
- Strictly **PyTorch-free** (`cartridges/` contains zero `torch` imports).
- One frozen shared `TreeAwarePrefixTransformer` backbone supports multiple domains with **different vocab sizes and rule counts** via compact `CartridgeAdapter` LoRA weights (~5.22 MB vs. ~300 MB base checkpoint = **57.5× compression**).
- In-memory adapter caching delivers instant repeat swaps (**0.0 ms** no-op, **~15 ms** cached hot-swap).

| Cartridge | Domain | Vocab | Rules | Key Capability |
|---|---|---:|---:|---|
| `python_core` | Single-list Python AST | 72 | 28 | Compositional `map`/`filter`/`sum`/`max`/`min` pipelines |
| `python_algo` | Algorithmic Python AST | 93 | 71 | Multi-arg functions, dicts, nested loops, early return (`two_sum`, `count_frequencies`) |
| `intel_8080` | Cycle-accurate Intel 8080 ASM | 67 | 33 | Authentic 8080 flags (`INR`/`DCR` preserve `CY`, `XRA A` 4 T-states, `CMA` touches no flags) |
| `atmega328p` | Bare-metal ATmega328P C | 140 | 58 | Hardware pin-conflict masking (`I2C` blocks `PC4`/`PC5`/`ADC4`/`ADC5` before softmax) |
| `arduino_project` | Stateful multi-turn Arduino `.ino` | 77 | 16 | Evolving `ProjectState` across turns, pin-conflict protection, single-writer `LED_PIN` ownership, optional `arduino-cli` compile check |

### What's New in v5.0 – v5.2
- **v5.0 (~100.8M Multi-Domain Backbone):** `configs/v5_multidomain.yaml` (`d_model=768`, `d_ff=3072`, `n_layers=14`, `n_heads=12`, `max_seq_len=1024` — **`100,829,184`** shared backbone params, **`100,884,480`** total incl. default `token_emb`). Pretrained across all 5 cartridges with isolated per-cartridge `CartridgeHeadPack`s (`scripts/generate_multidomain_data.py` + `scripts/train_multidomain_core.py`) and exported cleanly to `v5_core.pt` + `adapters/v5_<cartridge>.pt`.
- **v5.1 (Stateful Multi-Turn Web UI + `quintessa-router:v5`):** Thread-safe `ArduinoSessionStore` (`GET /api/session/<id>`, `POST /api/session/reset`), live **Hardware State** panel (Turn counter, occupied pin badges, mounted libraries, `arduino-cli` toggle, Reset Project), safe `--adapter-prefix v5_` isolation, compact `[SESSION ...]` routing header, and `quintessa-router:v5` (`986 MB` Q4_K_M, `5,800` self-validated 5-cartridge SFT rows, `max_seq_len: 896`).
- **v5.2 (Cartridge-Agnostic RLVR Trainer):** `scripts/train_adapter_rlvr.py` keeps `v5_core.pt` bit-for-bit frozen (SHA-256 verified every iteration), supports unlabeled `--discovery-tasks` (zero teacher ASTs), masks value-only negative samples out of policy loss, and checkpoints atomically with `--resume`.

---

## Why Quintessa Exists

LLMs sound confident even when emitting subtly broken low-level code. Quintessa enforces hardware, type, and arithmetic invariants **inside the search grammar and verifier**:

| Task | Typical LLM Output | Quintessa Verified Output |
|---|---|---|
| **Intel 8080 two's complement of `A`** | `MOV B, A` / `CMA B` / `INC B` *(invalid 8080 mnemonics & wrong operand syntax)* | `CMA` / `INR A` / `HLT` **(`16 T-states`, 5/5 verified in 3 sims / 53 ms)** |
| **ATmega328P `I2C` + `ADC4`** | Silently configures both `TWEN` and `ADC4` *(physical pin conflict on `PC4/SDA`)* | **Masked out pre-softmax & rejected post-closure** with `ValueError` hardware conflict |
| **1.5B Router Mental Math** | Random 5–7 element lists with wrong arithmetic (`sum_of_squares` drift) | **Zero-math symbolic specs** compiled deterministically in pure Python |

---

## Benchmarks (RTX 3060 Ti 8 GB, `bf16`)

### 1. `quintessa-router:1.5b` (Fine-Tuned `Qwen2.5-Coder-1.5B-Instruct`, Q4_K_M, 986 MB)
Trained locally with `bf16` LoRA (`rank=16`, `alpha=32`, 1.18% trainable params) on **4,800 verifier-backed SFT rows** (`85.6%` zero-math symbolic Pass-1 specs, `120` optimizer steps, **`val_loss = 0.1041`** down from `0.3456`).

| Held-Out Metric (20 unseen `val.jsonl` prompts) | Score |
|---|---|
| JSON Validity | **20 / 20 (100%)** |
| Cartridge Routing Accuracy | **20 / 20 (100%)** |
| `cartridge.parse_spec()` Pass Rate | **20 / 20 (100%)** |
| Zero-Math Symbolic Specs | **16 / 16 (100%)** *(4/4 `none` refusals clean)* |
| Warm Router Latency | **~210 ms avg** *(139–262 ms warm)* |

### 2. Live End-to-End 4-Cartridge Synthesis (`simulations=256`, `device=cuda`, `amp_dtype=bf16`)

| Prompt | Cartridge | Symbolic? | Verified | Sims | Router (ms) | Solve (ms) | Total (ms) |
|---|---|---|---|---:|---:|---:|---:|
| `sum_of_squares` | `python_core` | YES | **PASS 5/5** | 132 | 343 | 3170 | **3515** |
| `filter_even` | `python_core` | YES | **PASS 5/5** | **68** | 255 | 1615 | **1870** |
| `two_sum` | `python_algo` | YES | **PASS 5/5** | **13** | 345 | **542** | **963** |
| `count_frequencies` | `python_algo` | YES | **PASS 5/5** | **6** | 200 | **186** | **387** |
| `twos_complement` | `intel_8080` | YES | **PASS 5/5** | **3** | 209 | **53** | **326** |
| `Timer0 Fast PWM OC0A 50%` | `atmega328p` | YES | **PASS 4/4** | **6** | 266 | **131** | **488** |

### 3. Cartridge Synthesis & Cross-Domain Transfer Highlights
- **`python_algo` (15 tasks, 2 instances each):** **29 / 30 (96.7%)** solved at 256 sims.
- **`intel_8080` (held-out Tiers 1–3):** **36 / 36 (100%)** solved; frozen `v35_best.pt` Python backbone consistently outperforms a frozen blank core across every epoch (**5.22 MB** adapter vs. **300 MB** base = **57.5× compression**).
- **`atmega328p` (15 bare-metal tasks):** **15 / 15 (100%)** first-shot solve rate with authentic datasheet register contracts.

---

## 30-Second Quickstart

### 1. Environment & Tests
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q tests/
```
All **294** unit tests run fast on CPU with zero GPU or Ollama dependency required.

### 2. Local CLI / Interactive Hot-Swap REPL
```powershell
.\.venv\Scripts\python.exe scripts/solve_local.py --list-cartridges
.\.venv\Scripts\python.exe scripts/solve_local.py `
    --config configs/v3_synthesis.yaml `
    --ckpt checkpoints/v35_best.pt `
    --cartridge python_algo `
    --device cuda --amp-dtype bf16
```
Inside the REPL, hot-swap cartridges live with:
```text
:cartridge intel_8080
:cartridge atmega328p
:cartridge python_core
```

### 3. Web UI (`frontend_v4/`) with Full v5.0 Stack & `quintessa-router:v5`
```powershell
.\.venv\Scripts\python.exe -u frontend_v4/server.py `
    --config configs/v5_multidomain.yaml `
    --base-ckpt checkpoints/v5_core.pt `
    --adapter-prefix v5_ `
    --ollama-model quintessa-router:v5 `
    --device cuda --amp-dtype bf16 --simulations 256
```
Open `http://127.0.0.1:7862` in your browser. *(To run the legacy 30M v4.4 stack, use `--config configs/v3_synthesis.yaml --base-ckpt checkpoints/v35_best.pt --ollama-model quintessa-router:1.5b`.)*

> *Checkpoints and model weights (`v35_best.pt`, `checkpoints/adapters/*.pt`, `quintessa-router:1.5b`):* `[Download / Release Link Placeholder]`

---

## Documentation

Full guides live in [`docs/`](docs/README.md):

- **[Architecture & How It Works](docs/architecture.md)** — 3-Pass Separation of Powers, `TreeAwarePrefixTransformer`, typed heads, P-UCB MCTS, and LoRA `CartridgeAdapter`s.
- **[Translator & Router Guide](docs/translator.md)** — How `quintessa-router:1.5b` (`Qwen2.5-Coder-1.5B-Instruct`) was fine-tuned, Pass-1 JSON schemas, Ollama import, and AI-agent reference.
- **[How Quintessa Differs](docs/how-it-differs.md)** — Comparison against LLMs and pure symbolic solvers, where Quintessa shines, and honest current limitations.
- **[Training Guide](docs/training.md)** — How the backbone, LoRA adapters, and `quintessa-router:1.5b` were trained, plus exact reproduction commands.
- **[Cartridges Guide](docs/cartridges.md)** — Built-in domains and a step-by-step tutorial to build, train, and hot-swap your own cartridge.

---

## Repository Layout
```text
cartridges/     # Pure-Python, PyTorch-free Cartridge SDK + 4 domains (python_core, python_algo, intel_8080, atmega328p)
configs/        # YAML hyperparameters (model, search, LoRA/QLoRA translator training)
data/           # Reverse curriculum generators & replay buffers (generated *.jsonl datasets gitignored)
env/            # Symbolic math engine (SymPy verifier, immutable states)
env_code/       # Backward-compatible shims for python_core v3.5 checkpoints
frontend_v4/    # Retro-cyberpunk streaming chat web UI & local HTTP server
model/          # TreeAwarePrefixTransformer, typed Choice/Score heads, LoRA CartridgeAdapter
scripts/        # CLI solvers, adapter trainer, Ollama bridge, SFT data generator & QLoRA trainer
search/         # P-UCB MCTS engine
tests/          # Fast CPU unit test suite (pytest)
```

---

## What Broke & Current Limitations

Documenting the real engineering lessons from building and stress-testing v4.0–v4.4:

1. **Why LLMs must emit zero-math symbolic specs:** When `quintessa-router:1.5b` was trained to output random 5–7 element integer arrays (`[-5, 0, 1, 10, 10]`), it hit **20/20** JSON validity and **20/20** routing—but failed mental arithmetic on `sum_of_squares` and `256 - A`. Because Quintessa's verifier is strictly zero-hallucination, a single bad I/O pair causes MCTS to reject valid code. Moving all arithmetic into AST-whitelisted deterministic compilers fixed this permanently.
2. **Supervised OOD template lock-in (30M Core):** The current LoRA adapters excel at in-distribution templates (`two_sum`, `count_frequencies`, `prefix_sums`, `second_largest`, `PULLUP_PD2`, `Timer0 Fast PWM`, `(-A) & 0xFF`, `(A + B) & 0xFF` all solve in **3–68 sims**), while novel unseen compositions (e.g., `(A + B + 1) & 0xFF`, `(2 * A - 1) & 0xFF`, or `HIGH_PB5 + ADC_CH0` combined) can miss within 256–512 sims. Expanding procedural RLVR self-play beyond the 30M core is the focus of **v5.0**.
3. **Probe distribution parity matters:** Even minor mismatches between symbolic compiler outputs and training distributions hurt MCTS priors—e.g., `intel_8080` solved `(A + B) & 0xFF` in **28 sims** with 3 pairs vs. missing with 5 pairs; `atmega328p` required explicit `PD6`/`PD5`/`ADC_AVCC` feature tokens and `("DDRD", 4, 0)` for `PULLUP_PD2`; `python_core` `filter_even` flipped from `0/5` to **5/5 (68 sims)** once `[]` moved to index 0; `python_algo` `second_largest` needed non-negative ints.
4. **`transformers` v5 → Ollama `0.33.3` `rope_theta` quirk:** `transformers` v5.27.1 nests `rope_theta` inside `rope_parameters` and renames `torch_dtype` → `dtype`. Importing directly into Ollama corrupted RoPE embeddings (`@@@@...`) until `scripts/train_translator_qlora.py` injected top-level `rope_theta` and `torch_dtype` into `config.json`.
5. **Windows Hub kernels:** `transformers` v5 enables `liger-kernels` (which imports Linux-only `triton`) inside `model.train()`; passing `use_kernels=False` runs native PyTorch SDPA/CUDA kernels cleanly on Windows.

---

## License
Released under the [MIT License](LICENSE).
