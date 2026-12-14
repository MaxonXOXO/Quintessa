# AGENTS.md — sym-reasoner

## Project Mission
`sym-reasoner` is a neuro-symbolic reasoning engine built from scratch—no English tokens or generative LLM bloat in the core loop.
- **v1 Domain:** Symbolic Integration (designed over Expression ASTs to transfer cleanly to Python/C++ ASTs later).
- **System 1 (Intuition):** Compact Tree-Aware Prefix Transformer (PyTorch) with Jev-style strictly typed heads:
  - `Choice` head (policy): selects target AST node + discrete rewrite rule ID.
  - `Score` head (value): calibrated `[0, 1]` estimate of solvability/distance.
- **System 2 (Reasoning):** Deterministic SymPy rule engine + P-UCB MCTS search + strict symbolic verifier.

## Architecture & Module Boundaries
Keep all code strictly inside its designated package. Do not dump logic into notebooks or root scripts.
- `env/`: Deterministic symbolic game board (`tokenizer.py`, `rules.py`, `verifier.py`, `state.py`). **Zero PyTorch imports allowed in `env/`.**
- `data/`: Reverse curriculum generator (`F(x) -> diff -> scramble`) and self-play replay buffer.
- `model/`: PyTorch backbone (`transformer.py` with Tree Positional Encodings) and typed heads (`heads.py`).
- `search/`: System 2 MCTS loop (`mcts.py`) bridging `env/` and `model/`.
- `scripts/`: CLI entry points for supervised warm-start, self-play RLVR, and evaluation (run on Colab).
- `configs/`: YAML configs for all hyperparameters (never hardcode model dims, learning rates, or search budgets).
- `tests/`: Fast, CPU-friendly `pytest` unit tests.

## Non-Negotiable Engineering Rules
1. **Use `.venv`:** Always execute Python and `pytest` using the project's `.venv` interpreter.
2. **Immutable States:** Every state object in `env/state.py` must be immutable and hashable so MCTS tree branching never mutates sibling nodes.
3. **Zero-Hallucination Verification:** `env/verifier.py` must strictly verify candidate antiderivatives via SymPy differentiation (`simplify(diff(F) - f) == 0` with numeric spot-check fallback for complex trig/log forms). Never use approximate or learned verifiers.
4. **Strict Typed Outputs:** System 1 must only output fixed-vocabulary discrete choices (node index + rule ID) and calibrated scalar scores. No autoregressive text generation.
5. **Colab-Safe Checkpointing:** All training scripts must save checkpoints atomically (write to `*.tmp`, then `os.replace`) and support `--resume` from a specified directory.
6. **CPU/GPU Separation:** Keep `env/` and `tests/` fast on CPU. Heavy training runs on Google Colab; local tests must finish in under 10 seconds.

## Definition of Done (Mandatory Before Finishing Any Task)
- Write or update corresponding unit tests in `tests/` for every new function or module.
- Run `pytest -q tests/` and confirm **100% pass rate** before reporting completion.
- Keep diffs focused—do not refactor unrelated modules unless explicitly asked.
- Verify no temporary files, checkpoints (`*.pt`), or secrets are staged for Git.