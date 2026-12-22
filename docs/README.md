# Quintessa Documentation

Welcome to the documentation for **Quintessa v4.4** — a local-first neuro-symbolic program synthesis engine with hot-swappable domain cartridges and strict deterministic verification.

Start with the guide that matches what you want to do:

| Guide | What it covers |
|---|---|
| [Architecture & How It Works](architecture.md) | The 3-Pass Separation of Powers, `TreeAwarePrefixTransformer`, typed `Choice`/`Score` heads, P-UCB MCTS, LoRA `CartridgeAdapter`s, and zero-math symbolic specs. |
| [Translator & Router Guide](translator.md) | How `quintessa-router:1.5b` (`Qwen2.5-Coder-1.5B-Instruct`) works, Pass-1 zero-math JSON schemas, fine-tuning details, Ollama import/download, and an AI-agent quick reference. |
| [How Quintessa Differs](how-it-differs.md) | Side-by-side comparison with LLMs and pure symbolic solvers, where Quintessa shines, real failure-mode examples, and honest current limitations. |
| [Training Guide](training.md) | How the 30M backbone, domain adapters, and `quintessa-router:1.5b` translator were trained — plus exact commands to reproduce or train your own. |
| [Cartridges Guide](cartridges.md) | Details on all 4 built-in cartridges (`python_core`, `python_algo`, `intel_8080`, `atmega328p`) and a step-by-step tutorial to build, train, and hot-swap your own cartridge. |

---

## Quick Orientation

If you are seeing Quintessa for the first time, read in this order:

1. **[Architecture & How It Works](architecture.md)** — Understand the core idea in ~5 minutes.
2. **[How Quintessa Differs](how-it-differs.md)** — See where this approach beats standard LLMs and where it does not.
3. **[Cartridges Guide](cartridges.md)** — Explore the 4 domains or build a new one.
4. **[Training Guide](training.md)** — Reproduce training runs locally or on Colab.

## Repository Cheat Sheet

```text
cartridges/     # Pure-Python, PyTorch-free Cartridge SDK + 4 domains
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
