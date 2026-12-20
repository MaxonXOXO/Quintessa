"""Auto-discovery registry for Quintessa domain cartridges.

Zero PyTorch imports allowed in cartridges/.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Callable

from cartridges.base import Cartridge, CartridgeManifest

CartridgeFactory = Callable[[], Cartridge]

_DEFAULT_ROOT = Path(__file__).resolve().parent


class CartridgeRegistry:
    """Discovers, registers, and instantiates Quintessa domain cartridges."""

    def __init__(self, search_dir: str | Path | None = None) -> None:
        self._search_dir = Path(search_dir) if search_dir is not None else _DEFAULT_ROOT
        self._factories: dict[str, CartridgeFactory] = {}
        self._manifests: dict[str, CartridgeManifest] = {}
        self._discovered = False

    def discover(self, force: bool = False) -> None:
        """Scan cartridge subdirectories for manifest.json files."""
        if self._discovered and not force:
            return
        if not self._search_dir.is_dir():
            self._discovered = True
            return

        for child in sorted(self._search_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            manifest_path = child / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = CartridgeManifest.from_json(manifest_path)
            self._manifests[manifest.name] = manifest

        self._discovered = True

    def register(
        self,
        name: str,
        factory: CartridgeFactory,
        manifest: CartridgeManifest | None = None,
    ) -> None:
        """Explicitly register a cartridge factory (useful for tests/plugins)."""
        if not name or not name.strip():
            raise ValueError("Cartridge name must be non-empty")
        self._factories[name] = factory
        if manifest is not None:
            self._manifests[name] = manifest

    def list_cartridges(self) -> list[str]:
        """Return sorted list of all discovered and registered cartridge names."""
        self.discover()
        names = set(self._manifests.keys()) | set(self._factories.keys())
        return sorted(names)

    def get_manifest(self, name: str) -> CartridgeManifest:
        """Return the CartridgeManifest for the named cartridge."""
        self.discover()
        if name in self._manifests:
            return self._manifests[name]
        if name in self._factories:
            return self._factories[name]().manifest
        available = ", ".join(self.list_cartridges()) or "<none>"
        raise KeyError(f"Unknown cartridge {name!r}. Available: {available}")

    def load_cartridge(self, name: str) -> Cartridge:
        """Instantiate and return the requested Cartridge by name."""
        self.discover()
        if name in self._factories:
            return self._factories[name]()

        if name not in self._manifests:
            available = ", ".join(self.list_cartridges()) or "<none>"
            raise KeyError(f"Unknown cartridge {name!r}. Available: {available}")

        module_name = f"cartridges.{name}"
        try:
            mod = importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"Failed to import cartridge module {module_name!r}: {exc}"
            ) from exc

        factory = getattr(mod, "load_cartridge", None)
        if not callable(factory):
            raise AttributeError(
                f"Cartridge module {module_name!r} must expose callable load_cartridge()"
            )
        return factory()


_DEFAULT_REGISTRY = CartridgeRegistry()


def list_cartridges() -> list[str]:
    """List all cartridges available in the default registry."""
    return _DEFAULT_REGISTRY.list_cartridges()


def get_manifest(name: str) -> CartridgeManifest:
    """Return the manifest for a cartridge in the default registry."""
    return _DEFAULT_REGISTRY.get_manifest(name)


def load_cartridge(name: str) -> Cartridge:
    """Load a cartridge by name from the default registry."""
    return _DEFAULT_REGISTRY.load_cartridge(name)
