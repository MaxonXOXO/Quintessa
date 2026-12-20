"""python_core Cartridge wrapping existing env_code/ and data_code/ modules.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import ast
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
from data_code.generator import CodeProblemGenerator
from data_code.procedural import ProceduralCodeGenerator
from env_code.rules import CodeRuleID
from env_code.state import CodeSynthesisState
from env_code.tokenizer import encode_synthesis_state
from env_code.verifier import verify_program

_MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"


def _extract_io_examples(spec: Any) -> tuple[tuple[tuple[Any, ...], Any], ...]:
    if hasattr(spec, "io_examples"):
        raw = spec.io_examples
    else:
        raw = spec
    return tuple((tuple(inputs), output) for inputs, output in raw)


class PythonCoreCartridge(Cartridge):
    """Cartridge adapter for Quintessa v3.5 Python AST program synthesis."""

    def __init__(
        self,
        manifest: CartridgeManifest | None = None,
        max_steps: int = 24,
        max_depth: int = 12,
        max_exec_steps: int = 5000,
    ) -> None:
        self._manifest = (
            manifest if manifest is not None else CartridgeManifest.from_json(_MANIFEST_PATH)
        )
        self._max_steps = int(max_steps)
        self._max_depth = int(max_depth)
        self._max_exec_steps = int(max_exec_steps)

    @property
    def manifest(self) -> CartridgeManifest:
        return self._manifest

    def initial_state(self, spec: Any) -> CodeSynthesisState:
        io_examples = _extract_io_examples(spec)
        return CodeSynthesisState.from_io(
            io_examples=io_examples,
            max_steps=self._max_steps,
            max_depth=self._max_depth,
            max_exec_steps=self._max_exec_steps,
        )

    def legal_actions(self, state: CodeSynthesisState) -> list[tuple[tuple[int, ...], CodeRuleID]]:
        return state.get_legal_actions()

    def step(
        self,
        state: CodeSynthesisState,
        action: tuple[Any, int],
    ) -> CodeSynthesisState:
        return state.apply_action(action)

    def is_terminal(self, state: CodeSynthesisState) -> bool:
        return state.is_terminal

    def verify(self, state: CodeSynthesisState, spec: Any) -> VerificationResult:
        io_examples = _extract_io_examples(spec)
        res = verify_program(
            state.tree,
            io_examples,
            max_exec_steps=state.max_exec_steps,
        )
        return VerificationResult(
            solved=bool(res.is_solved),
            pass_ratio=float(res.pass_ratio),
            soft_score=float(res.soft_score),
            passed=int(res.passed),
            total=int(res.total),
            output=res.code,
            error=res.error,
        )

    def encode(self, state: CodeSynthesisState) -> EncodedTree:
        tids, depths, parents = encode_synthesis_state(
            io_examples=list(state.io_examples),
            partial_ast=state.tree,
        )
        return EncodedTree(
            tokens=tuple(tids),
            depths=tuple(depths),
            parent_indices=tuple(parents),
        )

    def render(self, state: CodeSynthesisState) -> str:
        return ast.unparse(state.tree)

    def generate_problem(
        self,
        rng: random.Random,
        tier: int = 1,
        randomize_io: bool = True,
    ) -> ProblemSpec:
        """Generate a single verified ProblemSpec using the procedural or curated generator."""
        seed = rng.getrandbits(32)
        if randomize_io:
            proc_gen = ProceduralCodeGenerator(seed=seed)
            for _ in range(5):
                candidates = proc_gen.generate(
                    count=1, max_attempts=200, randomize_io=True
                )
                if candidates:
                    prob = candidates[0]
                    return ProblemSpec(
                        problem_id=prob.problem_id,
                        tier=prob.tier,
                        task_name=prob.task_name,
                        io_examples=_extract_io_examples(prob.io_examples),
                        reference_code=prob.reference_code,
                        reference_actions=tuple(prob.reference_actions),
                    )

        curated = CodeProblemGenerator(seed=seed)
        prob = curated.generate_problem(tier=tier)
        io_examples = list(prob.io_examples)
        if randomize_io:
            num_pairs = rng.randint(2, max(2, min(6, len(io_examples))))
            rng.shuffle(io_examples)
            io_examples = io_examples[:num_pairs]
        return ProblemSpec(
            problem_id=prob.problem_id,
            tier=prob.tier,
            task_name=prob.task_name,
            io_examples=_extract_io_examples(io_examples),
            reference_code=prob.reference_code,
            reference_actions=tuple(prob.reference_actions),
        )


def load_cartridge() -> PythonCoreCartridge:
    """Factory entry point used by CartridgeRegistry."""
    return PythonCoreCartridge()
