"""Plugin registry enabling zero-friction hot-swapping of pipeline stages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_SOURCES: dict[str, type[Any]] = {}
_ESTIMATORS: dict[str, type[Any]] = {}
_FILTERS: dict[str, type[Any]] = {}
_SOLVERS: dict[str, type[Any]] = {}
_VIEWERS: dict[str, type[Any]] = {}


def _register(store: dict[str, type[Any]], name: str) -> Callable[[type[Any]], type[Any]]:
    def decorator(cls: type[Any]) -> type[Any]:
        store[name] = cls
        cls.plugin_name = name
        return cls

    return decorator


def register_source(name: str) -> Callable[[type[Any]], type[Any]]:
    return _register(_SOURCES, name)


def register_estimator(name: str) -> Callable[[type[Any]], type[Any]]:
    return _register(_ESTIMATORS, name)


def register_filter(name: str) -> Callable[[type[Any]], type[Any]]:
    return _register(_FILTERS, name)


def register_solver(name: str) -> Callable[[type[Any]], type[Any]]:
    return _register(_SOLVERS, name)


def register_viewer(name: str) -> Callable[[type[Any]], type[Any]]:
    return _register(_VIEWERS, name)


def _create(store: dict[str, type[Any]], kind: str, name: str, **kwargs: Any) -> Any:
    ensure_builtin_plugins_loaded()
    if name not in store:
        available = ", ".join(sorted(store.keys())) or "(none)"
        raise KeyError(f"Unknown {kind} plugin '{name}'. Available: {available}")
    return store[name](**kwargs)


def create_source(name: str, **kwargs: Any) -> Any:
    return _create(_SOURCES, "source", name, **kwargs)


def create_estimator(name: str, **kwargs: Any) -> Any:
    return _create(_ESTIMATORS, "estimator", name, **kwargs)


def create_filter(name: str, **kwargs: Any) -> Any:
    return _create(_FILTERS, "filter", name, **kwargs)


def create_solver(name: str, **kwargs: Any) -> Any:
    return _create(_SOLVERS, "solver", name, **kwargs)


def create_viewer(name: str, **kwargs: Any) -> Any:
    return _create(_VIEWERS, "viewer", name, **kwargs)


def list_plugins() -> dict[str, list[str]]:
    ensure_builtin_plugins_loaded()
    return {
        "sources": sorted(_SOURCES.keys()),
        "estimators": sorted(_ESTIMATORS.keys()),
        "filters": sorted(_FILTERS.keys()),
        "solvers": sorted(_SOLVERS.keys()),
        "viewers": sorted(_VIEWERS.keys()),
    }


_LOADED = False


def ensure_builtin_plugins_loaded() -> None:
    """Import all built-in plugin modules once so their decorators populate the registry."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    # Each module uses lazy imports for heavy ML packages so registering never crashes
    import posture_perfect.estimators  # noqa: F401
    import posture_perfect.filters  # noqa: F401
    import posture_perfect.solvers  # noqa: F401
    import posture_perfect.sources  # noqa: F401
    import posture_perfect.viewers  # noqa: F401
