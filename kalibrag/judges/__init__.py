"""Judge backend subpackage providing LiteLLM, dummy, and multi-judge ensemble scorers.

Purpose:
    Groups judge backend implementations used by LLM-scored evaluation tracks.
Inputs / Outputs:
    Accepts evaluation prompts and returns scalar floats or structured claim-proof verdicts.
Architecture Fit:
    Implements ``BaseJudgeBackend`` and integrates with ``CachingJudgeBackend`` and ``Runner``.
"""
