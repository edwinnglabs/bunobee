"""The bunobee model classes. ``HierarchicalCount`` and ``SeedEnsemble`` are imported from here on first use."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bunobee.models.base import SeedEnsemble
    from bunobee.models.count import HierarchicalCount

__all__ = ["HierarchicalCount", "SeedEnsemble"]


def __getattr__(name: str) -> Any:
    # Lazy, so that importing one model module does not import the others.
    if name == "HierarchicalCount":
        from bunobee.models.count import HierarchicalCount

        return HierarchicalCount
    if name == "SeedEnsemble":
        from bunobee.models.base import SeedEnsemble

        return SeedEnsemble
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
