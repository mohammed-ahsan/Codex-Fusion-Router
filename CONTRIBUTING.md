# Contributing

Thanks for helping improve Codex Fusion Router. Contributions should preserve the existing OpenAI-compatible endpoints and Codex routing behavior unless a change is explicitly discussed.

## Development setup

- Python 3.11 or later
- The official Codex CLI for integration with signed-in Codex profiles
- No third-party Python runtime dependencies

Run the test suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

Keep changes focused, add regression tests for behavior changes, and update the README for user-facing changes. Do not commit credentials, local configuration (`config.toml`), local state, or account caches. Use the sanitized `config.example.toml` as the configuration template.

## Pull requests

Describe the user-visible change, note any compatibility impact, and include the validation command and its result. Ensure all tests pass before submitting.
