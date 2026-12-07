"""Explicit adapter configuration allowlist; never import a caller module path."""

from dataclasses import dataclass
from pathlib import Path

from ..evidence import _registry, read_json, read_reference
from ..reporting import local_path
from ..schema import ArtifactReference, require

SUPPORTED_ADAPTERS = ("v7_xgboost_v1",)


@dataclass(frozen=True, slots=True)
class AdapterBinding:
    """Adapter-specific source paths stay outside generic CLI orchestration."""

    adapter: object
    protected_paths: tuple[Path, ...]

    def __post_init__(self):
        require(
            type(self.protected_paths) is tuple
            and bool(self.protected_paths)
            and all(
                isinstance(p, Path) and p.is_absolute() for p in self.protected_paths
            ),
            "adapter must declare protected absolute source paths",
        )
        object.__setattr__(
            self,
            "protected_paths",
            tuple(local_path(p).resolve() for p in self.protected_paths),
        )


def load_adapter(settings, snapshot, base):
    require(
        type(settings) is dict and settings.get("id") in SUPPORTED_ADAPTERS,
        "unsupported adapter",
    )
    require(
        set(settings) == {"id", "evidence_root", "bundle_root"},
        "invalid adapter configuration",
    )
    require(snapshot.adapter_id == settings["id"], "adapter binding mismatch")
    from .v7 import V7Adapter, participant_registry

    root = (Path(base) / local_path(settings["evidence_root"])).resolve()
    bundle = (Path(base) / local_path(settings["bundle_root"])).resolve()
    require(root.is_dir() and bundle.is_dir(), "missing adapter source")
    header = read_json(read_reference(root, snapshot.run_reference))
    reference = ArtifactReference(**header["references"]["registry.json"])
    require(reference.path == "registry.json", "wrong registry reference")
    registry = _registry(read_json(read_reference(root, reference)))
    require(
        participant_registry(snapshot.identity, registry) == snapshot.registry,
        "adapter registry binding mismatch",
    )
    return AdapterBinding(V7Adapter(root, bundle, registry), (root, bundle))
