"""Central name-and-dotted-path component registry for KalibRAG.

Purpose:
    Resolves built-in component names or ``module:Class`` dotted paths with lazy evaluator loading.
Inputs / Outputs:
    Maps string identifiers across adapters, evaluators, judge backends, and reporters to classes/factories.
Architecture Fit:
    Decouples configuration strings in ``EvalConfig`` from concrete implementations.
"""

from __future__ import annotations

import importlib
from typing import Callable, Type


class Registry:
    """Central registry for evaluators, adapters, judge backends, and reporters.

    Deliberately NOT entry-points/auto-discovery based. kalibrag never imports
    third-party packages on its own — every extension is either a built-in
    registered here at import time, or a dotted path ("your.module:YourClass")
    a user points their own config at. This keeps kalibrag from ever being on
    the hook for someone else's plugin code.
    """

    def __init__(self) -> None:
        self._evaluators: dict[str, Type] = {}
        self._adapters: dict[str, Type] = {}
        self._judge_backends: dict[str, Type] = {}
        self._reporters: dict[str, Type] = {}
        self._metrics: dict[str, Callable] = {}

    # -- built-in / programmatic registration --------------------------------

    def register_evaluator(self, name: str, cls: Type | str) -> None:
        self._evaluators[name] = cls  # type: ignore[assignment]

    def register_adapter(self, name: str, cls: Type | str) -> None:
        self._adapters[name] = cls  # type: ignore[assignment]

    def register_judge_backend(self, name: str, cls: Type | str) -> None:
        self._judge_backends[name] = cls  # type: ignore[assignment]

    def register_reporter(self, name: str, cls: Type | str) -> None:
        self._reporters[name] = cls  # type: ignore[assignment]

    def metric(self, name: str) -> Callable:
        """Decorator to register a bare scoring function without writing a
        full BaseEvaluator subclass: ``@registry.metric("my_metric")``."""

        def wrap(fn: Callable) -> Callable:
            self._metrics[name] = fn
            return fn

        return wrap

    def get_metric(self, name: str) -> Callable:
        return self._metrics[name]

    # -- resolution: built-in name OR dotted path "module.sub:ClassName" ----

    def resolve_evaluator(self, ref: str) -> Type:
        return self._resolve(ref, self._evaluators)

    def resolve_adapter(self, ref: str) -> Type:
        return self._resolve(ref, self._adapters)

    def resolve_judge_backend(self, ref: str) -> Type:
        return self._resolve(ref, self._judge_backends)

    def resolve_reporter(self, ref: str) -> Type:
        return self._resolve(ref, self._reporters)

    @staticmethod
    def _import_dotted(ref: str) -> Type:
        module_path, class_name = ref.split(":", 1)
        module_path = module_path.strip()
        class_name = class_name.strip()
        if not module_path or not class_name:
            raise ValueError(f"Invalid dotted-path reference {ref!r}; expected 'module.submodule:ClassName'.")
        try:
            module = importlib.import_module(module_path)
        except ImportError as exc:
            raise ImportError(
                f"Could not import module '{module_path}' referenced by '{ref}': {exc}. "
                "Dotted-path references must be importable from your project "
                "(e.g. run kalibrag from your project root, or install it as a package)."
            ) from exc
        try:
            return getattr(module, class_name)
        except AttributeError as exc:
            raise AttributeError(
                f"Module '{module_path}' has no attribute '{class_name}' (from '{ref}')."
            ) from exc

    def _resolve(self, ref: str, table: dict[str, Type]) -> Type:
        if ref in table:
            entry = table[ref]
            if isinstance(entry, str) and ":" in entry:
                resolved = self._import_dotted(entry)
                table[ref] = resolved
                return resolved
            return entry
        if ":" in ref:
            return self._import_dotted(ref)
        raise KeyError(
            f"'{ref}' is not a built-in and is not a dotted path "
            f"('your.module:YourClassName'). Known built-ins: {sorted(table)}"
        )


# One shared instance — built-ins register themselves here on `import kalibrag`.
registry = Registry()
