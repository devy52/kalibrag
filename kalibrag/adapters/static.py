"""Built-in static adapter returning precomputed outputs stored in dataset metadata.

Purpose:
    Enables offline evaluation of pre-generated system outputs without invoking a live endpoint.
Inputs / Outputs:
    Reads ``metadata["precomputed_output"]`` (and optional context/cost); returns ``AdapterResponse`` or string.
Architecture Fit:
    Default ``static`` adapter registered under ``adapter: static``.
"""

from __future__ import annotations

from typing import Any, Optional

from kalibrag.contracts.adapter import BaseAdapter


class StaticAdapter(BaseAdapter):
    """Adapter for datasets where the output was already generated offline —
    you just want to score existing (input, output) pairs. Every example's
    metadata must include a "precomputed_output" key.

    For a live system, write your own adapter instead: it's the one part of
    kalibrag meant to live in your project, not this package.
    """

    def run(self, example_input: str, metadata: Optional[dict[str, Any]] = None) -> str:
        if not metadata or "precomputed_output" not in metadata:
            raise ValueError(
                "StaticAdapter requires metadata['precomputed_output'] on every "
                "example. Use your own BaseAdapter subclass to call a live system."
            )
        value = metadata["precomputed_output"]
        return "" if value is None else str(value)
