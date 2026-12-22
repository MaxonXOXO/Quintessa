# How Quintessa Differs (and Where It Shines)

Quintessa is **not** trying to replace general-purpose coding LLMs for writing entire web apps or refactoring large repositories. It is built for a different problem: **small, high-assurance, domain-specific synthesis where silent mistakes are unacceptable**.

---

## 1. Side-by-Side Comparison

| Dimension | Standard LLM | LLM + Unit Tests (Retry Loop) | Pure Symbolic Solver | **Quintessa v4.4** |
|---|---|---|---|---|
| **How code is produced** | Autoregressive English/subword tokens | Autoregressive generation + post-hoc retry | Exhaustive / heuristic rule search | **Typed `Choice`/`Score` Transformer + P-UCB MCTS over domain grammar** |
| **Correctness guarantee** | None (plausible text ≠ valid code) | Only as good as generated tests | High, within fixed rules | **Strict deterministic verifier (SymPy / Sandbox / 8080 Emu / AVR Sim)** |
| **Can emit illegal syntax / Z80 bleed / pin conflicts?** | Yes — silently | Yes, if tests miss it | Usually blocked by grammar | **No — masked out *pre-softmax* and re-checked post-closure** |
| **Behavior when unsure** | Often hallucinates confidently | Burns tokens retrying | Times out | **Honest refusal (`solved=False`)** |
| **Compute / VRAM footprint** | Large (typically 7B–70B+ or cloud API) | Large + multiple full generations | CPU-only, often slow on big spaces | **~30M frozen core + ~5.22 MB adapter + 986 MB Q4 router (runs locally on 8 GB GPU)** |
| **Adding a new narrow domain** | Fine-tune full model or hope prompting works | Same + write eval harness | Hand-craft solver heuristics | **Plug in a PyTorch-free Cartridge + train a ~5.22 MB LoRA adapter** |
| **Multi-domain serving** | Multiple checkpoints or giant prompt | Multiple checkpoints or giant prompt | Separate binaries | **Single frozen backbone, ~15 ms cached hot-swap** |

---

## 2. Areas Where Quintessa Is Genuinely Better

### 1. Low-Level ISA & Cycle-Accurate Assembly (`intel_8080`)
General LLMs routinely mix up Intel 8080 and Z80 syntax or forget which flags instructions touch.
- **Task:** Intel 8080 two's complement of register `A`.
- **Typical LLM output:** `MOV B, A` / `CMA B` / `INC B` *(invalid 8080 mnemonics & wrong operand syntax)*.
- **Quintessa output:** `CMA` / `INR A` / `HLT` (**16 T-states**, 5/5 verified in **3 MCTS sims / 53 ms**).
- The emulator models authentic 8080 flag semantics (for example, `INR`/`DCR` preserve `CY`, `XRA A` takes 4 T-states, `CMA` touches no flags).

### 2. Bare-Metal Hardware Invariants (`atmega328p`)
A microcontroller register bug won't always cause a compiler error — it silently breaks hardware.
- **Task:** Enable both `I2C` and `ADC4`.
- **Typical LLM output:** Silently configures both `TWEN` and `ADC4` *(physical pin conflict on `PC4/SDA`)*.
- **Quintessa behavior:** Conflicting pin/peripheral actions are **masked out before softmax** during synthesis and **rejected post-closure** with a `ValueError` hardware conflict if requested explicitly.

### 3. Zero-Math Routing Reliability
Because the 1.5B router only emits **symbolic specs** (never mental arithmetic), deterministic Python compilers compute exact I/O pairs and register contracts with **zero arithmetic drift**.

### 4. Reproducible, Fast Local Inference
With an RTX 3060 Ti (8 GB, `bf16`), measured end-to-end times (router + synthesis + verification):
- `intel_8080` (`twos_complement`): **326 ms total** (3 sims, 53 ms solve)
- `python_algo` (`count_frequencies`): **387 ms total** (6 sims, 186 ms solve)
- `atmega328p` (`Timer0 Fast PWM OC0A 50%`): **488 ms total** (6 sims, 131 ms solve)
- `python_algo` (`two_sum`): **963 ms total** (13 sims, 542 ms solve)
- `python_core` (`filter_even`): **1870 ms total** (68 sims, 1615 ms solve)
- `python_core` (`sum_of_squares`): **3515 ms total** (132 sims, 3170 ms solve)

### 5. Lightweight Cross-Domain Transfer
Instead of storing a separate full checkpoint per domain, one frozen `v35_best.pt` Python backbone (~300 MB) serves all four domains via **~5.22 MB LoRA adapters** (**57.5× compression**). In the `intel_8080` ablation, transferring from the frozen Python backbone consistently outperformed a frozen blank core across every epoch.

---

## 3. When *Not* to Use Quintessa

Quintessa is the wrong tool if you need:
- Open-ended multi-file software engineering, UI layout, or prose generation.
- Domains where you cannot write a deterministic verifier or simulator.
- Arbitrary novel compositions outside the grammar rules of your active cartridge.

---

## 4. Honest Limitations & Engineering Lessons (v4.0–v4.4)

Open-source showcases are more useful when they document what *actually broke*:

1. **Supervised OOD template lock-in (30M core):** Current LoRA adapters excel on in-distribution templates (`two_sum`, `count_frequencies`, `prefix_sums`, `second_largest`, `PULLUP_PD2`, `Timer0 Fast PWM`, `(-A) & 0xFF`, `(A + B) & 0xFF`), solving them in **3–68 sims**. Novel unseen compositions (like `(A + B + 1) & 0xFF`, `(2 * A - 1) & 0xFF`, or combined `HIGH_PB5 + ADC_CH0`) can miss within 256–512 sims. Broader procedural RLVR self-play is the target for v5.0.
2. **Probe distribution parity matters:** Even small differences between symbolic compiler outputs and training probe distributions shift MCTS priors:
   - `intel_8080`: `(A + B) & 0xFF` solved in **28 sims** with 3 canonical pairs vs. missing with 5.
   - `python_core`: `filter_even` flipped from `0/5` to **5/5 (68 sims)** once `[]` moved to index 0.
   - `python_algo`: `second_largest` needed non-negative ints.
   - `atmega328p`: required explicit `PD6`/`PD5`/`ADC_AVCC` feature tokens and `("DDRD", 4, 0)` for `PULLUP_PD2`.
3. **LLM mental arithmetic fails under strict verification:** Training the 1.5B router to output raw integer arrays caused `sum_of_squares` and `256 - A` arithmetic errors — which a zero-hallucination verifier rightfully rejects. Symbolic spec compilers permanently solved this.
4. **`transformers` v5 → Ollama `rope_theta` quirk:** `transformers` v5.27.1 nests `rope_theta` inside `rope_parameters` and renames `torch_dtype` → `dtype`. Importing directly into Ollama corrupted RoPE embeddings until `scripts/train_translator_qlora.py` injected top-level `rope_theta` and `torch_dtype` into `config.json`.
5. **Windows Hub kernels:** `transformers` v5 enables `liger-kernels` (which imports Linux-only `triton`) during `model.train()`. Passing `use_kernels=False` runs native PyTorch SDPA/CUDA kernels cleanly on Windows.
