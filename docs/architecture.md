# Architecture & How Quintessa Works

Quintessa does not ask an LLM to generate final code directly. Instead, it separates **understanding user intent** from **searching over legal programs** and **proving correctness**.

This separation has two core pieces:
- **System 1 (Intuition):** A compact, typed `TreeAwarePrefixTransformer` (plus an optional LoRA `CartridgeAdapter`) that scores candidate AST/ISA/register rewrite rules and estimates solvability.
- **System 2 (Reasoning):** A deterministic rule engine, P-UCB Monte Carlo Tree Search (MCTS), and a strict domain verifier that only accepts programs passing **every** constraint.

---

## 1. The 3-Pass Separation of Powers

When a user sends a natural-language prompt through the web UI or Ollama bridge, Quintessa executes three distinct passes:

```mermaid
flowchart LR
    U["Natural Language Prompt"] --> P1["Pass 1: quintessa-router:1.5b\n(986 MB Q4_K_M, ~210 ms warm)"]
    P1 -->|"Zero-Math Symbolic Spec\n(JSON: spec / directives)"| C["Deterministic Spec Compiler\n(Pure Python, Zero eval())"]
    C -->|"Exact Verified I/O Pairs /\nRegister Contracts"| P2["Pass 2: Frozen Backbone + LoRA Adapter\n+ P-UCB MCTS + Legality Masks"]
    P2 --> V{"Strict Deterministic Verifier\n(SymPy / Sandbox / 8080 Emu / AVR Sim)"}
    V -->|"PASSED / FAILED\n+ Verified Code"| P3["Pass 3: Grounded Narrator\n(2-3 Sentences, Never Alters Code)"]
    P3 --> O["User / CLI / Web UI"]
```

### Pass 1 — Intent Routing (LLM → Symbolic Spec)
A small fine-tuned router model (`quintessa-router:1.5b`, based on `Qwen2.5-Coder-1.5B-Instruct`) classifies the request into:
- The target cartridge (`python_core`, `python_algo`, `intel_8080`, `atmega328p`, or `none` for out-of-scope prompts).
- A **zero-math symbolic specification** (e.g., an AST-whitelisted expression or hardware directive list) instead of hand-computed input/output examples.

A pure-Python deterministic compiler then turns that symbolic spec into exact, verified I/O pairs or register contracts. No `eval()` is used — compilers use strict AST whitelists (for example, `_safe_eval_8080_expr` in `cartridges/intel_8080/cartridge.py`).

### Pass 2 — Guided Symbolic Synthesis (System 1 + System 2)
Once the spec is compiled, the LLM is completely out of the loop:
1. The active cartridge constructs an **immutable initial state** from the spec.
2. `P-UCB MCTS` (`search/mcts.py`) explores legal grammar actions `(node_ref, rule_id)`.
3. At each expansion, System 1 predicts:
   - **Policy (`ChoiceHead`):** Probabilities over legal `(node_position, rule_id)` pairs only.
   - **Value (`ScoreHead`):** A calibrated scalar in `[0, 1]` estimating distance/solvability.
4. Every candidate terminal state is checked by the cartridge's **strict deterministic verifier**.
5. If a candidate passes 100% of checks, search stops early (`stop_on_first_solve: true`) and returns the verified output. If the simulation budget expires with no verified solution, Quintessa reports failure honestly.

### Pass 3 — Grounded Narration (Optional)
For chat-based UX, the router LLM writes a short 2–3 sentence explanation grounded strictly in the verifier result. **It never edits or overwrites the synthesized code.**

---

## 2. System 1: `TreeAwarePrefixTransformer` & Typed Heads

Defined in `model/transformer.py` and `model/heads.py`.

### Why Tree-Aware?
Standard language models treat code as a flat sequence of English/subword tokens. Quintessa encodes each search state as a **prefix AST/state sequence** containing three aligned integer arrays (`EncodedTree`):

- `tokens` — discrete domain token IDs (no English BPE vocabulary)
- `depths` — tree depth of each node
- `parent_indices` — index of each node's parent in the prefix sequence

Inside `TreeAwarePrefixTransformer.forward(...)`, each token embedding is the sum of four learned embeddings:

```text
x = token_emb(token_id)
  + pos_emb(position)
  + depth_emb(clamped_depth)
  + parent_offset_emb(position - parent_index)
```

These pass through `LayerNorm`, `Dropout`, and a Pre-LN Transformer Encoder (`norm_first=True`, `GELU`).

### Base Model Dimensions (`configs/v3_synthesis.yaml`)
| Parameter | v1/v2 Integration | v3.5 / v4.x Synthesis Backbone |
|---|---:|---:|
| `d_model` | 256 | 512 |
| `n_heads` | 8 | 8 |
| `n_layers` | 6 | 8 |
| `d_ff` | 1024 | 2048 |
| `max_seq_len` | 128 / 160 | 384 |
| `max_depth` | 32 | 32 |
| `dropout` | 0.1 | 0.1 |

### Strictly Typed Output Heads (`model/heads.py`)
System 1 **never generates free-form text**. It has exactly two heads:

1. **`ChoiceHead` (Policy):** A 2-layer GELU MLP projecting `(B, L, d_model) -> (B, L, num_rules)`.
   - Before softmax, `masked_choice_probs(...)` casts logits to `float32`, fills every illegal `(node, rule)` entry with `-1e9`, and applies softmax over the flattened `(L * num_rules)` action space.
   - Invalid syntax, out-of-scope variables, and hardware pin conflicts are **impossible to select**.
2. **`ScoreHead` (Value):** A 2-layer GELU MLP projecting the `<CLS>` representation `(B, d_model) -> (B,)` through `sigmoid` into `[0, 1]`.

---

## 3. System 2: P-UCB MCTS (`search/mcts.py`)

System 2 bridges the cartridge environment and System 1 using **P-UCB Monte Carlo Tree Search**:

- **Immutable states:** Every state object is immutable and hashable so branching never mutates sibling nodes.
- **Configured via YAML (`SearchConfig`):**
  - `num_simulations` (default `256` for `v3_synthesis.yaml`)
  - `c_puct` (`1.5`)
  - `max_steps` (`24`)
  - `dirichlet_alpha` (`0.3`), `dirichlet_epsilon` (`0.25`) for exploration during self-play
  - `value_discount` (`0.95` default in `SearchConfig`, `0.92` in `v3_synthesis.yaml` training)
  - `stop_on_first_solve` (`true`)
- **Batched evaluation support:** Supports both single-state evaluators and `BatchEvaluatorFn` for fast GPU search.

---

## 4. Hot-Swappable LoRA `CartridgeAdapter` (`model/adapter.py`)

Different domains have different token vocabularies and different rule counts (`python_core`: 72/28, `python_algo`: 93/71, `intel_8080`: 67/33, `atmega328p`: 140/58).

Instead of training and storing a separate ~300 MB checkpoint per domain, Quintessa freezes the shared `TreeAwarePrefixTransformer` backbone and swaps a compact **`CartridgeAdapter`** containing:

1. Domain-specific `token_embedding` (`vocab_size × d_model`)
2. Domain-specific `choice_head` (`d_model → num_rules`)
3. Domain-specific `score_head` (`d_model → 1`)
4. Lightweight **`LoRALinear`** residual adapters attached to each Transformer layer's:
   - `out_proj` (`d_model → d_model`)
   - `linear1` (`d_model → d_ff`)
   - `linear2` (`d_ff → d_model`)

### Why this design works cleanly
- **Exact identity at init:** `lora_B` is zero-initialized, so an untrained adapter outputs `base(x) + 0 == base(x)`.
- **Zero base-weight mutation:** Base `nn.Linear` weights are stored outside `state_dict` / registered parameters so adapter optimizers and checkpoints can never overwrite the shared backbone.
- **57.5× smaller checkpoints:** ~5.22 MB per adapter vs. ~300 MB for the base checkpoint.
- **Instant hot-swapping:** `attach_adapter(model, adapter)` cleanly detaches the previous adapter first. With in-memory caching, repeat swaps are **0.0 ms** (no-op) or **~15 ms** (cached swap).

---

## 5. Why Zero-Math Symbolic Specs Matter

A subtle trap in neuro-symbolic systems is asking a small LLM to generate test cases like:
> "Give me 5 `[input_list, sum_of_squares]` pairs."

In early v4.x tests, `quintessa-router:1.5b` achieved 20/20 valid JSON and 20/20 routing accuracy, **but occasionally miscalculated arithmetic** (e.g., `sum_of_squares` or `256 - A`). Because Quintessa's verifier is strictly zero-hallucination, a single wrong I/O pair causes MCTS to reject the *correct* program.

Moving all arithmetic into pure-Python, AST-whitelisted symbolic compilers eliminated this failure mode completely.

---

## 6. Key Engineering Boundaries

- **Zero PyTorch in `env/` and `cartridges/`:** Domain environments, grammars, emulators, and verifiers are pure Python so tests and CPU data generation stay fast and portable.
- **Strict verification:** Every cartridge returns a `VerificationResult` with a strict Python `bool` `solved`, `pass_ratio`, and `soft_score` in `[0.0, 1.0]`.
- **No `eval()` on LLM output:** All symbolic spec compilers use strict AST whitelists or explicit directive lookup tables.
- **Colab-safe atomic checkpointing:** Checkpoints write to `*.tmp` and swap with `os.replace` so interrupted runs never corrupt checkpoints.
