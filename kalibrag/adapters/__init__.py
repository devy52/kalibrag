"""Adapter subpackage providing system-under-test connectors for KalibRAG.

Purpose:
    Groups built-in static, HTTP, Python callable, and GraphRAG subgraph adapters.
Inputs / Outputs:
    Each adapter accepts a query input and metadata and returns text or ``AdapterResponse``.
Architecture Fit:
    Implements ``BaseAdapter`` contracts registered at package import time.
"""
