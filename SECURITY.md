# Security & Privacy Policy

## Reporting a Vulnerability or Data-Leakage Issue

Please **do not** open a public GitHub issue for security vulnerabilities, credential leaks, or unsafe data-handling bugs.

Report them privately through GitHub Security Advisories:

- **Private disclosure route**: <https://github.com/devy52/kalibrag/security/advisories/new>

When submitting a private report, please include:
1. `kalibrag --version`, Python version, and operating system.
2. Affected module, CLI command, or adapter/judge configuration.
3. Minimal reproduction steps or proof-of-concept (with real credentials and sensitive enterprise documents redacted).
4. Expected vs. actual security or data-handling behavior.

We will acknowledge reports, verify and document a fix, and coordinate disclosure before publishing details.

## Safe Public Issue Hygiene

When filing normal bug reports, integration failures, or metric disagreements in public GitHub issues:
- Strip all API keys (`OPENAI_API_KEY`, `FIREWORKS_API_KEY`, bearer tokens, headers).
- Replace proprietary documents, customer queries, and internal URLs with synthetic minimal examples.
- See the **Data Handling & Privacy** section in `README.md` for details on what `kalibrag` sends to LLM judge providers and what it writes locally.
