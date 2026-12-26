# Cartridges Guide & SDK Tutorial

In Quintessa, a **cartridge** is a self-contained, **PyTorch-free** domain plugin that defines:
1. What a search state looks like (`initial_state`, `encode`, `render`)
2. What legal grammar/rewrite actions exist (`legal_actions`, `step`, `is_terminal`)
3. How to prove a solution is correct (`verify`)
4. How to generate training problems (`generate_problem`)
5. Optionally, how to parse user/router specs (`parse_spec`)

Because every cartridge shares the same `Cartridge` interface (`cartridges/base.py`), a single frozen `TreeAwarePrefixTransformer` backbone can hot-swap between completely different programming languages, ISAs, and hardware domains using ~5.22 MB LoRA adapters.

---

## 1. Built-In Cartridges

Values below come directly from each cartridge's `manifest.json` (verified via `scripts/solve_local.py --list-cartridges`):

| Cartridge | Version | Vocab | Rules | Max Seq Len | Default Checkpoint / Adapter | Domain & Verifier |
|---|---|---:|---:|---:|---|---|
| `python_core` | `3.5.0` | 72 | 28 | 384 | `checkpoints/v35_best.pt` | Single-list Python AST (`map`/`filter`/`sum`/`max`/`min`). Sandbox execution verifier. |
| `python_algo` | `1.0.0` | 93 | 71 | 384 | `checkpoints/adapters/python_algo_v42.pt` | Multi-arg algorithmic Python AST (`list[int]`, `int`, `bool`, `dict[int, int]`, nested loops, early return). |
| `intel_8080` | `1.0.0` | 67 | 33 | 384 | `checkpoints/adapters/intel_8080.pt` | Cycle-accurate Intel 8080 8-bit assembly with authentic flags (zero Z80 bleed). Pure-Python 8080 emulator. |
| `atmega328p` | `1.0.0` | 140 | 58 | 384 | `checkpoints/adapters/atmega328p_v43.pt` | Bare-metal ATmega328P register initialization with hardware pin-multiplexing conflict masks & peripheral simulator. |
| `arduino_project` | `0.1.0` | 77 | 16 | 384 | `checkpoints/adapters/arduino_project_v50.pt` | Stateful multi-turn Arduino `.ino` synthesis & delta-editing with pin-conflict contracts, single-writer `LED_PIN` ownership, and optional `arduino-cli` compile check. |

> **v5.0 Multi-Domain Core:** When launched with `--config configs/v5_multidomain.yaml --base-ckpt checkpoints/v5_core.pt --adapter-prefix v5_`, `LocalSolver` resolves `checkpoints/adapters/v5_<cartridge>.pt` across all 5 cartridges and never falls back to legacy 30M `manifest.json` paths.

### Highlights of Each Domain
- **`python_core`:** The original v3.5 synthesis domain and the training domain for the shared frozen backbone.
- **`python_algo`:** Scales the AST grammar to 71 rules for classic algorithmic tasks (`two_sum`, `count_frequencies`, `prefix_sums`, `second_largest`, etc.). Benchmark: **29 / 30 (96.7%)** solved at 256 sims.
- **`intel_8080`:** Enforces authentic 8080 semantics (`INR`/`DCR` preserve `CY`, `XRA A` is 4 T-states, `CMA` touches no flags). Includes an AST-whitelisted symbolic spec compiler (`compile_8080_symbolic_spec`) for exact 8-bit arithmetic. Benchmark: **36 / 36 (100%)** held-out Tiers 1–3.
- **`atmega328p`:** Encodes datasheet register contracts and masks physical pin conflicts (e.g., `I2C` blocks `PC4`/`PC5`/`ADC4`/`ADC5`) **before softmax**. Benchmark: **15 / 15 (100%)** first-shot solve rate.
- **`arduino_project`:** Evolves an immutable `ProjectState` ("Semantic KV-Cache") across turns on `arduino:avr:uno` (`D2`–`D13`, `A0`–`A5`, PWM/I2C/SPI). Enforces zero pin conflicts across turns, strips prior autonomous blink/fade blocks when linking rules take ownership of `LED_PIN`, tolerates flipped `{ROLE: PIN}` router maps and `"SERIAL"` in `requirements.roles`, and supports optional `arduino-cli` `compile_check=True` (gracefully returning `compiled=None` when not installed).

---

## 2. How Cartridge Discovery & Hot-Swapping Work

`cartridges/registry.py` auto-discovers cartridges by scanning subdirectories of `cartridges/` for `manifest.json`.

When you run:
```powershell
.\.venv\Scripts\python.exe scripts/solve_local.py --list-cartridges
```
the registry reads every `manifest.json` without importing PyTorch or instantiating heavy modules.

When you load a cartridge:
```python
from cartridges.registry import load_cartridge
cartridge = load_cartridge("intel_8080")
```
it imports `cartridges.<name>` and calls its required `load_cartridge()` factory function.

Inside the interactive REPL (`scripts/solve_local.py`), swap domains live without restarting:
```text
:cartridge intel_8080
:cartridge atmega328p
:cartridge python_core
```

---

## 3. Non-Negotiable Rules for Writing a Cartridge

1. **Zero PyTorch imports** anywhere inside `cartridges/`. Keep everything pure Python.
2. **Immutable, hashable states** so MCTS tree branching never mutates sibling nodes (`@dataclass(frozen=True)` with `tuple`s, never `list`s or `dict`s).
3. **Strict deterministic `verify()`** returning `VerificationResult(solved: bool, pass_ratio: float, soft_score: float, ...)`. `solved` must be a strict Python `bool` (`True`/`False`), and ratios must stay in `[0.0, 1.0]`.
4. **Aligned `EncodedTree`:** `tokens`, `depths`, and `parent_indices` must all have the exact same length and fit within `max_seq_len`.
5. **Safe `parse_spec()`:** Never call `eval()` on user or LLM strings. Use JSON parsing, directive lookup tables, or strict AST whitelists.

---

## 4. Step-by-Step: Build Your Own Cartridge

### Step 1 — Create the Package Layout
```text
cartridges/my_domain/
├── __init__.py       # Exposes load_cartridge() -> MyDomainCartridge
├── manifest.json     # Metadata discovered by CartridgeRegistry
├── cartridge.py      # Subclasses cartridges.base.Cartridge
├── state.py          # Immutable, hashable search state
├── rules.py          # Discrete RuleID enum, legal_actions, pure step()
├── tokenizer.py      # encode(state) -> EncodedTree
├── verifier.py       # Strict deterministic VerificationResult
└── generator.py      # generate_problem(rng, tier) -> ProblemSpec
```

### Step 2 — Write `manifest.json`
```json
{
  "name": "my_domain",
  "version": "1.0.0",
  "description": "Short description of the domain and verifier.",
  "vocab_size": 64,
  "num_rules": 24,
  "max_seq_len": 384,
  "default_adapter_path": "checkpoints/adapters/my_domain.pt"
}
```
> Keep `vocab_size` ≥ max token ID + 1, and `num_rules` ≥ number of discrete rule IDs.

### Step 3 — Implement the `Cartridge` Subclass (`cartridge.py`)
```python
from pathlib import Path
import random
from typing import Any

from cartridges.base import (
    Cartridge,
    CartridgeManifest,
    EncodedTree,
    ProblemSpec,
    VerificationResult,
)

_MANIFEST = CartridgeManifest.from_json(Path(__file__).with_name("manifest.json"))


class MyDomainCartridge(Cartridge):
    @property
    def manifest(self) -> CartridgeManifest:
        return _MANIFEST

    def initial_state(self, spec: Any) -> Any:
        # Build immutable initial state from ProblemSpec
        ...

    def legal_actions(self, state: Any) -> list[tuple[Any, int]]:
        # Return legal (node_ref, rule_id) actions; invalid/conflicting actions MUST be omitted
        ...

    def step(self, state: Any, action: tuple[Any, int]) -> Any:
        # Pure transition: return a NEW immutable state
        ...

    def is_terminal(self, state: Any) -> bool:
        # Return True if complete or out of step budget
        ...

    def verify(self, state: Any, spec: Any) -> VerificationResult:
        # Strictly verify state against spec (zero hallucination)
        return VerificationResult(
            solved=all_passed,
            pass_ratio=passed / max(1, total),
            soft_score=soft_score,
            passed=passed,
            total=total,
            output=self.render(state),
        )

    def encode(self, state: Any) -> EncodedTree:
        # Return aligned (tokens, depths, parent_indices) tuples
        return EncodedTree(tokens=..., depths=..., parent_indices=...)

    def render(self, state: Any) -> str:
        # Human-readable output string (code, assembly, config, etc.)
        ...

    def generate_problem(self, rng: random.Random, tier: int = 1) -> ProblemSpec:
        # Return a verifiable ProblemSpec with reference_actions for supervised adapter training
        ...

    # Optional: override parse_spec(raw_text) if your domain uses custom syntax
    # or a zero-math symbolic spec compiler.
```

> **Tip for `train_adapter.py`:** If your state uses tuple AST paths instead of flat integer token indices, implement `state.to_tensors_with_paths(max_seq_len=...)` so `scripts/train_adapter.py` maps each `node_ref` in `reference_actions` to its exact prefix token position.

### Step 4 — Export `load_cartridge()` (`__init__.py`)
```python
from cartridges.my_domain.cartridge import MyDomainCartridge


def load_cartridge() -> MyDomainCartridge:
    return MyDomainCartridge()


__all__ = ["MyDomainCartridge", "load_cartridge"]
```

### Step 5 — Train a LoRA Adapter on Your Cartridge
```powershell
.\.venv\Scripts\python.exe scripts/train_adapter.py `
    --config configs/v3_synthesis.yaml `
    --base-ckpt checkpoints/v35_best.pt `
    --cartridge my_domain `
    --out-adapter checkpoints/adapters/my_domain.pt `
    --num-problems 200 `
    --epochs 5 `
    --batch-size 32 `
    --lr 1e-3 `
    --rank 16 --alpha 32 `
    --device cuda --amp-dtype bf16
```

### Step 6 — Test It!
1. Write fast CPU unit tests in `tests/test_my_domain.py` covering:
   - Registry discovery (`"my_domain" in list_cartridges()`)
   - State immutability & hashability
   - Legality masks (conflicts omitted)
   - Verifier correctness (passing, partial, and failing cases)
   - `encode()` length alignment
   - `generate_problem()` round-trip verification (`verify(replay(reference_actions)).solved is True`)
2. Run `.\.venv\Scripts\python.exe -m pytest -q tests/test_my_domain.py`.
3. Verify zero `torch` imports in `cartridges/my_domain/`.
4. Launch interactively:
   ```powershell
   .\.venv\Scripts\python.exe scripts/solve_local.py `
       --config configs/v3_synthesis.yaml `
       --ckpt checkpoints/v35_best.pt `
       --cartridge my_domain `
       --device cuda --amp-dtype bf16
   ```

---

## 5. How to Measure Cross-Domain Transfer

Curious whether the frozen `v35_best.pt` backbone actually helps your new domain? Run an ablation with `--blank-core`:

```powershell
# Baseline: randomly initialized frozen backbone
.\.venv\Scripts\python.exe scripts/train_adapter.py `
    --config configs/v3_synthesis.yaml `
    --blank-core `
    --cartridge my_domain `
    --out-adapter checkpoints/adapters/my_domain_blank.pt `
    --num-problems 200 --epochs 5 --device cuda --amp-dtype bf16
```

Compare the loss curve and held-out solve rate against the adapter trained on `--base-ckpt checkpoints/v35_best.pt`.
