# Repository guidance

## Project

This repository contains Codex Fusion Router, a local OpenAI-compatible Codex gateway implemented in the `fusion_router` package. `router.py` remains a compatibility launcher/import module. The project targets Python 3.11+ and uses only the standard library at runtime.

## Working conventions

- Keep changes focused and preserve the router's existing API and routing behavior unless the task requests a behavior change.
- Keep credentials out of source, configuration examples, and version control. Prefer environment variables for provider keys; never inspect or print secret-bearing files such as `.env` or `keys.txt`.
- Use the existing standard-library `unittest` suite; do not add dependencies without a clear need.
- Update `README.md` when user-facing setup, configuration, or behavior changes.

## Validation

Run the test suite from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
