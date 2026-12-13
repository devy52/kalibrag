"""Abstract adapter contract and normalized response container for systems under test.

Purpose:
    Defines ``BaseAdapter`` and ``AdapterResponse`` (output, retrieved context, metadata, latency).
Inputs / Outputs:
    Accepts query strings and row metadata; returns output strings or structured ``AdapterResponse`` objects.
Architecture Fit:
    System-under-test extension boundary implemented by ``static``, ``http``, ``callable``, and user adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

@dataclass
class AdapterResponse:
    """Structured result returned by a system-under-test adapter."""

    output: str
    context: Optional[list[str]] = None
    latency_ms: Optional[float] = None
    metadata: Optional[dict[str, Any]] = None


class BaseAdapter(ABC):
    """Contract for wrapping the system under test."""

    @abstractmethod
    def run(
        self, example_input: str, metadata: Optional[dict[str, Any]] = None
    ) -> str | AdapterResponse:
        raise NotImplementedError


