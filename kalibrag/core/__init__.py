"""Core orchestration, configuration, caching, calibration, and reporting modules for KalibRAG.

Purpose:
    Houses dataset loaders, Pydantic config, disk cache, rate limiting, statistical calibration, and runner logic.
Inputs / Outputs:
    Transforms YAML/dict configurations and JSONL datasets into ``EvalResult`` objects and reports.
Architecture Fit:
    Provides the shared execution harness consumed by ``kalibrag.api``, ``kalibrag.cli``, and evaluators.
"""
