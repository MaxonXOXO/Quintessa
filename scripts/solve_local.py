"""Local interactive CLI: synthesize verified Python from I/O examples with Quintessa."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from cartridges.base import Cartridge
from cartridges.naming import apply_heuristic_renames
from cartridges.registry import get_manifest, list_cartridges, load_cartridge
from model.adapter import (
    attach_adapter,
    detach_adapter,
    is_adapter_checkpoint,
    load_adapter,
)
from model.heads import QuintessaSystemOne
from model.transformer import ModelConfig
from scripts.checkpoint import load_checkpoint
from scripts.train_supervised import resolve_device
from search.mcts import MCTS, SearchConfig
from training.code_dataset import resolve_amp_dtype

IOExamples = list[tuple[tuple, Any]]

REPL_HELP = (
    "Enter I/O pairs as: [[1,2,3], 6]; [[-2,0,4], 2]   (each pair is [input, output])\n"
    "Commands: :cartridge <name> [adapter_path]  :help  :quit"
)


@dataclass(frozen=True)
class SolveReport:
    solved: bool
    code: str | None
    passed: int
    total: int
    simulations: int
    latency_ms: float
    error: str | None = None


def _pair_to_io(pair: Any) -> tuple[tuple, Any]:
    if isinstance(pair, dict):
        if "input" not in pair or "output" not in pair:
            raise ValueError("JSON object pairs need 'input' and 'output' keys")
        inp, out = pair["input"], pair["output"]
    elif isinstance(pair, (list, tuple)) and len(pair) == 2:
        inp, out = pair
    else:
        raise ValueError(f"Each pair must be [input, output], got: {pair!r}")
    return (inp,), out


def parse_io_string(text: str) -> IOExamples:
    """Parse '[[1,2,3], 6]; [[-2,0,4], 2]' into I/O examples (single list argument)."""
    segments = [s.strip() for s in text.split(";") if s.strip()]
    if not segments:
        raise ValueError("No I/O pairs provided")
    examples: IOExamples = []
    for seg in segments:
        try:
            pair = json.loads(seg)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON pair {seg!r}: {exc}") from exc
        examples.append(_pair_to_io(pair))
    return examples


def parse_io_json(text: str) -> IOExamples:
    """Parse a JSON array of [input, output] pairs or {'input','output'} objects."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError("--json-io must be a non-empty JSON array of pairs")
    return [_pair_to_io(p) for p in data]


class LocalSolver:
    """Loads a Quintessa checkpoint once and solves arbitrary I/O specs."""

    def __init__(
        self,
        config_path: Path,
        ckpt_path: Path,
        device: str = "auto",
        amp_dtype: str = "auto",
        simulations: int = 128,
        c_puct: float = 1.5,
        prior_temp: float = 1.0,
        min_prior_prob: float = 0.0,
        rollout_depth: int = 0,
        rollout_temp: float = 0.0,
        add_dirichlet_noise: bool = False,
        seed: int = 0,
        cartridge: str | Cartridge = "python_core",
        raw_names: bool = False,
        adapter_path: str | Path | None = None,
        adapter_prefix: str | None = None,
        adapter_dir: str | Path | None = None,
    ) -> None:
        self.cartridge: Cartridge = (
            load_cartridge(cartridge) if isinstance(cartridge, str) else cartridge
        )
        self.raw_names = bool(raw_names)
        self.active_adapter_path: str | None = None
        self._adapter_cache: dict[tuple[str, str | None], Any] = {}
        self._is_adapter_cache: dict[str, bool] = {}
        self._active_swap_key: tuple[str, str | None] | None = None

        cfg_name = Path(config_path).name.lower()
        ckpt_name = Path(ckpt_path).name.lower()
        if adapter_prefix is None and ("v5_multidomain" in cfg_name or ckpt_name == "v5_core.pt"):
            self.adapter_prefix: str | None = "v5_"
        else:
            self.adapter_prefix = adapter_prefix if adapter_prefix else None

        if adapter_dir is not None:
            self.adapter_dir: Path | None = Path(adapter_dir)
        elif self.adapter_prefix is not None:
            sibling = Path(ckpt_path).parent / "adapters"
            self.adapter_dir = sibling if sibling.is_dir() else Path("checkpoints/adapters")
        else:
            self.adapter_dir = None

        self.model_cfg = ModelConfig.from_yaml(config_path)
        base = SearchConfig.from_yaml(config_path)
        self.search_cfg = replace(
            base, num_simulations=int(simulations), c_puct=float(c_puct)
        )
        self.device = resolve_device(device)
        self.amp = resolve_amp_dtype(amp_dtype, self.device)
        self.model = QuintessaSystemOne(self.model_cfg).to(self.device)
        load_checkpoint(ckpt_path, self.model, optimizer=None, map_location=self.device)
        self.model.eval()
        self.prior_temp = float(prior_temp)
        self.min_prior_prob = float(min_prior_prob)
        self.rollout_depth = int(rollout_depth)
        self.rollout_temp = float(rollout_temp)
        self.add_dirichlet_noise = bool(add_dirichlet_noise)
        self.seed = seed

        self._apply_adapter_for_cartridge(self.cartridge, adapter_path=adapter_path)

    def _resolve_adapter_path(
        self,
        cart: Cartridge,
        adapter_path: str | Path | None = None,
    ) -> str | None:
        if adapter_path is not None:
            return str(Path(adapter_path))
        if self.adapter_prefix is not None:
            base_dir = self.adapter_dir or Path("checkpoints/adapters")
            candidate = base_dir / f"{self.adapter_prefix}{cart.manifest.name}.pt"
            key = str(candidate)
            is_adapter = self._is_adapter_cache.get(key)
            if is_adapter is None:
                is_adapter = is_adapter_checkpoint(candidate)
                self._is_adapter_cache[key] = is_adapter
            if is_adapter:
                return key
            # Never fall back to legacy 30M manifest adapters when adapter_prefix is active.
            return None
        default_path = cart.manifest.default_adapter_path
        if default_path is not None:
            key = str(Path(default_path))
            is_adapter = self._is_adapter_cache.get(key)
            if is_adapter is None:
                is_adapter = is_adapter_checkpoint(default_path)
                self._is_adapter_cache[key] = is_adapter
            if is_adapter:
                return key
        return None

    def _apply_adapter_for_cartridge(
        self,
        cart: Cartridge,
        adapter_path: str | Path | None = None,
    ) -> None:
        resolved = self._resolve_adapter_path(cart, adapter_path=adapter_path)
        cache_key = (cart.manifest.name, resolved)

        if resolved is not None:
            adapter = self._adapter_cache.get(cache_key)
            if adapter is None:
                adapter, _meta = load_adapter(Path(resolved), device=self.device)
                adapter.eval()
                self._adapter_cache[cache_key] = adapter
            attach_adapter(self.model, adapter)
            self.active_adapter_path = resolved
        else:
            detach_adapter(self.model)
            self.active_adapter_path = None
        self._active_swap_key = cache_key

    def swap_cartridge(
        self,
        name: str,
        adapter_path: str | Path | None = None,
    ) -> tuple[str, float]:
        """Hot-swap the active Cartridge and CartridgeAdapter on the loaded backbone.

        Uses an in-memory adapter cache keyed by `(cartridge_name, resolved_adapter_path)`
        and short-circuits as a no-op if that exact pair is already mounted.
        """
        t0 = time.perf_counter()
        if name == self.cartridge.manifest.name:
            resolved_same = (
                str(Path(adapter_path))
                if adapter_path is not None
                else self._resolve_adapter_path(self.cartridge, adapter_path=None)
            )
            if self._active_swap_key == (name, resolved_same):
                return name, 0.0
            new_cart = self.cartridge
        else:
            new_cart = load_cartridge(name)
            resolved_new = self._resolve_adapter_path(new_cart, adapter_path=adapter_path)
            if self._active_swap_key == (new_cart.manifest.name, resolved_new):
                self.cartridge = new_cart
                return new_cart.manifest.name, 0.0

        self._apply_adapter_for_cartridge(new_cart, adapter_path=adapter_path)
        self.cartridge = new_cart
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return new_cart.manifest.name, latency_ms

    def startup_banner(self) -> str:
        amp_name = "none" if self.amp is None else str(self.amp).replace("torch.", "")
        adapter_label = self.active_adapter_path or "base"
        return (
            f"cartridge={self.cartridge.manifest.name} adapter={adapter_label} "
            f"device={self.device} amp_dtype={amp_name} "
            f"simulations={self.search_cfg.num_simulations} "
            f"c_puct={self.search_cfg.c_puct:g} prior_temp={self.prior_temp:g} "
            f"min_prior_prob={self.min_prior_prob:g} "
            f"rollout_depth={self.rollout_depth} rollout_temp={self.rollout_temp:g} "
            f"add_dirichlet_noise={self.add_dirichlet_noise} seed={self.seed}"
        )

    def _batch_predict(self, states: list[Any]):
        return self.model.predict_states_batch(states, amp_dtype=self.amp)

    def solve(self, spec_or_io: Any) -> SolveReport:
        if isinstance(spec_or_io, str):
            spec = self.cartridge.parse_spec(spec_or_io)
            total = len(spec.io_examples)
        elif hasattr(spec_or_io, "io_examples"):
            spec = spec_or_io
            total = len(spec.io_examples)
        else:
            spec = spec_or_io
            total = len(spec_or_io)
        t0 = time.perf_counter()
        try:
            root = self.cartridge.initial_state(spec)
            cart_max_steps = int(getattr(self.cartridge, "max_steps", 0) or 0)
            effective_max_steps = max(self.search_cfg.max_steps, cart_max_steps)
            if hasattr(root, "max_steps") and getattr(root, "max_steps") != effective_max_steps:
                root = replace(root, max_steps=effective_max_steps)
            active_search_cfg = (
                replace(self.search_cfg, max_steps=effective_max_steps)
                if effective_max_steps != self.search_cfg.max_steps
                else self.search_cfg
            )
            searcher = MCTS(
                evaluator=self.model.predict_state,
                config=active_search_cfg,
                seed=self.seed,
                prior_temp=self.prior_temp,
                min_prior_prob=self.min_prior_prob,
                rollout_depth=self.rollout_depth,
                rollout_temp=self.rollout_temp,
            )
            res = searcher.search_batch(
                [root],
                num_simulations=self.search_cfg.num_simulations,
                batch_predict_fn=self._batch_predict,
                add_dirichlet_noise=self.add_dirichlet_noise,
            )[0]
        except Exception as exc:  # e.g. state too long for the model
            return SolveReport(
                False, None, 0, total, 0, (time.perf_counter() - t0) * 1000.0, str(exc)
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if res.solved and res.final_state is not None:
            v = self.cartridge.verify(res.final_state, spec)
            rendered = self.cartridge.render(res.final_state)
            if not self.raw_names and self.cartridge.manifest.name == "python_core":
                rendered = apply_heuristic_renames(rendered)
            return SolveReport(
                solved=v.solved,
                code=rendered,
                passed=v.passed,
                total=v.total,
                simulations=res.simulations_run,
                latency_ms=latency_ms,
            )
        return SolveReport(
            False, None, 0, total, res.simulations_run, latency_ms,
            "No verified program found within the search budget",
        )


def format_report(report: SolveReport) -> str:
    lines = []
    if report.code:
        lines += ["Synthesized code:", report.code, ""]
    status = "PASSED" if report.solved else "FAILED"
    lines.append(f"Verification : {status} ({report.passed}/{report.total} I/O pairs)")
    lines.append(f"MCTS sims    : {report.simulations}")
    lines.append(f"Latency      : {report.latency_ms:.1f} ms")
    if report.error and not report.solved:
        lines.append(f"Note         : {report.error}")
    return "\n".join(lines)


def run_repl(
    solve_fn: Callable[[Any], SolveReport],
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    banner: str | None = None,
    swap_fn: Callable[[str, str | None], tuple[str, float]] | None = None,
    parse_fn: Callable[[str], Any] | None = None,
) -> None:
    header = banner if banner is not None else "Quintessa interactive solver."
    output_fn(f"{header}\n{REPL_HELP}")
    active_parse = parse_fn if parse_fn is not None else parse_io_string
    while True:
        try:
            line = input_fn("io> ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            return
        if not line:
            continue
        if line in (":q", ":quit", "exit", "quit"):
            return
        if line in (":h", ":help"):
            output_fn(REPL_HELP)
            continue
        if line.startswith(":cartridge"):
            if swap_fn is None:
                output_fn("[Error] Cartridge hot-swap is unavailable in this session")
                continue
            parts = line.split()
            if len(parts) < 2:
                output_fn("[Error] Usage: :cartridge <name> [adapter_path]")
                continue
            cart_name = parts[1]
            adapter_arg = parts[2] if len(parts) > 2 else None
            try:
                swapped_name, ms = swap_fn(cart_name, adapter_arg)
                output_fn(f"Swapped to cartridge={swapped_name} in {ms:.2f} ms")
            except Exception as exc:
                output_fn(f"[Error] Failed to swap cartridge: {exc}")
            continue
        try:
            examples = active_parse(line)
        except ValueError as exc:
            output_fn(f"[Error] {exc}")
            continue
        output_fn(format_report(solve_fn(examples)))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive local Quintessa solver")
    p.add_argument("--config", type=Path, default=Path("configs/v3_synthesis.yaml"))
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/v35_best.pt"))
    p.add_argument(
        "--cartridge",
        type=str,
        default="python_core",
        help="Domain cartridge name to load (default: python_core)",
    )
    p.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="Optional path to a CartridgeAdapter checkpoint (.pt)",
    )
    p.add_argument(
        "--list-cartridges",
        action="store_true",
        help="List discovered domain cartridges and exit",
    )
    p.add_argument(
        "--raw-names",
        action="store_true",
        help="Display raw canonical VAR_0/VAR_1 identifiers without heuristic renaming",
    )
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--io", type=str, default=None, help='e.g. "[[1,2,3], 6]; [[-2,0,4], 2]"')
    p.add_argument("--json-io", type=str, default=None, help="JSON array of [input, output] pairs")
    p.add_argument("--simulations", type=int, default=128)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--prior-temp", type=float, default=1.0)
    p.add_argument("--min-prior-prob", type=float, default=0.0)
    p.add_argument("--rollout-depth", type=int, default=0)
    p.add_argument("--rollout-temp", type=float, default=0.0)
    p.add_argument(
        "--add-dirichlet-noise",
        action="store_true",
        help="Enable root Dirichlet noise (off by default to match eval_code_bench.py)",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_cartridges:
        for name in list_cartridges():
            m = get_manifest(name)
            print(f"{m.name} v{m.version} (vocab={m.vocab_size}, rules={m.num_rules}): {m.description}")
        return 0
    if args.io and args.json_io:
        print("[Error] Use only one of --io or --json-io", file=sys.stderr)
        return 2
    solver = LocalSolver(
        config_path=args.config,
        ckpt_path=args.ckpt,
        device=args.device,
        amp_dtype=args.amp_dtype,
        simulations=args.simulations,
        c_puct=args.c_puct,
        prior_temp=args.prior_temp,
        min_prior_prob=args.min_prior_prob,
        rollout_depth=args.rollout_depth,
        rollout_temp=args.rollout_temp,
        add_dirichlet_noise=args.add_dirichlet_noise,
        seed=args.seed,
        cartridge=args.cartridge,
        raw_names=args.raw_names,
        adapter_path=args.adapter,
    )
    if args.io is None and args.json_io is None:
        run_repl(
            solver.solve,
            banner=f"Quintessa interactive solver.\n{solver.startup_banner()}",
            swap_fn=solver.swap_cartridge,
            parse_fn=lambda text: solver.cartridge.parse_spec(text),
        )
        return 0
    raw_spec = args.io if args.io is not None else args.json_io
    try:
        parsed_spec = solver.cartridge.parse_spec(raw_spec)
    except ValueError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2
    print(f"Startup: {solver.startup_banner()}")
    report = solver.solve(parsed_spec)
    print(format_report(report))
    return 0 if report.solved else 1


if __name__ == "__main__":
    sys.exit(main())
