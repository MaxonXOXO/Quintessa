"""Quintessa v4.0 Cartridge Plugin SDK (strictly PyTorch-free)."""

from cartridges.base import (
    Cartridge,
    CartridgeManifest,
    CartridgeProtocol,
    EncodedTree,
    ProblemSpec,
    VerificationResult,
)
from cartridges.registry import (
    CartridgeRegistry,
    get_manifest,
    list_cartridges,
    load_cartridge,
)

__all__ = [
    "Cartridge",
    "CartridgeManifest",
    "CartridgeProtocol",
    "CartridgeRegistry",
    "EncodedTree",
    "ProblemSpec",
    "VerificationResult",
    "get_manifest",
    "list_cartridges",
    "load_cartridge",
]
