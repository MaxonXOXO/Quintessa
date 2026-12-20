"""Pure-Python multi-arg algorithmic Python AST synthesis cartridge (v4.2)."""

from cartridges.python_algo.cartridge import PythonAlgoCartridge, load_cartridge
from cartridges.python_algo.generator import (
    AlgoProblemGenerator,
    AlgoProblemSpec,
    ProceduralAlgoGenerator,
)
from cartridges.python_algo.rules import (
    AlgoRuleID,
    apply_algo_rule,
    get_legal_algo_actions,
)
from cartridges.python_algo.state import AlgoSynthesisState
from cartridges.python_algo.tokenizer import (
    ALGO_VOCAB,
    AlgoVocab,
    encode_algo_state,
    encode_algo_state_with_paths,
    make_initial_algo_ast,
)
from cartridges.python_algo.verifier import (
    evaluate_algo_program,
    strict_results_equal,
    verify_algo_program,
)

__all__ = [
    "ALGO_VOCAB",
    "AlgoProblemGenerator",
    "AlgoProblemSpec",
    "AlgoRuleID",
    "AlgoSynthesisState",
    "AlgoVocab",
    "ProceduralAlgoGenerator",
    "PythonAlgoCartridge",
    "apply_algo_rule",
    "encode_algo_state",
    "encode_algo_state_with_paths",
    "evaluate_algo_program",
    "get_legal_algo_actions",
    "load_cartridge",
    "make_initial_algo_ast",
    "strict_results_equal",
    "verify_algo_program",
]
