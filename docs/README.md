# Quintessa Documentation

Welcome to the documentation for **Quintessa v5.2** — a local-first neuro-symbolic program synthesis engine with a ~100.8M multi-domain backbone, 5 hot-swappable domain cartridges, stateful multi-turn Arduino synthesis, and strict deterministic verification.

Start with the guide that matches what you want to do:

| Guide | What it covers |
|---|---|
| [Architecture & How It Works](architecture.md) | The 3-Pass Separation of Powers, `TreeAwarePrefixTransformer`, typed `Choice`/`Score` heads, P-UCB MCTS, LoRA `CartridgeAdapter`s, and zero-math symbolic specs. |
| [Translator & Router Guide](translator.md) | How `quintessa-router:v5` (`Qwen2.5-Coder-1.5B-Instruct`, 5 cartridges + `[SESSION ...]` multi-turn header) works, Pass-1 zero-math JSON schemas, fine-tuning details, and Ollama import. |
| [How Quintessa Differs](how-it-differs.md) | Side-by-side comparison with LLMs and pure symbolic solvers, where Quintessa shines, real failure-mode examples, and honest current limitations. |
| [Training Guide](training.md) | How the 30M/100M backbones, domain adapters, RLVR self-play trainer (`train_adapter_rlvr.py`), and router were trained — plus exact commands to reproduce. |
| [Cartridges Guide](cartridges.md) | Details on all 5 built-in cartridges (`python_core`, `python_algo`, `intel_8080`, `atmega328p`, `arduino_project`) and a step-by-step tutorial to build, train, and hot-swap your own cartridge. |

---

## Quick Orientation

If you are seeing Quintessa for the first time, read in this order:

1. **[Architecture & How It Works](architecture.md)** — Understand the core idea in ~5 minutes.
2. **[How Quintessa Differs](how-it-differs.md)** — See where this approach beats standard LLMs and where it does not.
3. **[Cartridges Guide](cartridges.md)** — Explore the 4 domains or build a new one.
4. **[Training Guide](training.md)** — Reproduce training runs locally or on Colab.

## Repository Cheat Sheet

```text
cartridges/     # Pure-Python, PyTorch-free Cartridge SDK + 5 domains (incl. arduino_project)
configs/        # YAML configs for model dims, search budgets, and LoRA/QLoRA training
data/           # Symbolic integration reverse curriculum & replay buffer
data_code/      # Python AST synthesis problem generators (templated + procedural)
env/            # Original v1/v2 symbolic integration environment (SymPy verifier)
env_code/       # Backward-compatible shims for python_core v3.5 checkpoints
frontend_v4/    # Retro-cyberpunk streaming chat web UI & local HTTP server
interface/      # Solver API & bridge interfaces
model/          # TreeAwarePrefixTransformer, typed heads, LoRA CartridgeAdapter
scripts/        # CLI solvers, trainers, data generators, Ollama bridge
search/         # P-UCB MCTS engine
tests/          # Fast CPU unit test suite (pytest)
```
