# Codex Fusion Router

[![Tests](https://github.com/mohammad-ahsan/codex-fusion-router/actions/workflows/tests.yml/badge.svg)](https://github.com/mohammad-ahsan/codex-fusion-router/actions/workflows/tests.yml) [![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A local, OpenAI-compatible multi-model router for Codex. It routes through official Codex App Server sessions authenticated with ChatGPT, with optional CC Switch sign-ins. Runs on Python 3.11+ with no third-party runtime dependencies. It does not use OpenAI API keys for Codex App Server routing.

## Features

- **Native Codex integration:** Responses API, SSE streaming, tool calls/results, compaction-compatible event forwarding, and Codex turn-state handling.
- **Local by default:** Binds to loopback, relies on Codex's own host tools and approvals, and keeps sign-in tokens out of HTTP responses and logs.
- **Multiple profiles and accounts:** Routes among signed-in Codex profiles or optional CC Switch cached accounts, honoring availability and quota signals.
- **Model and effort selection:** Chooses from the signed-in model catalog, supports model pinning and reasoning-effort adaptation, and can escalate based on task signals.
- **OpenAI-compatible APIs:** Exposes `/v1/responses`, `/v1/chat/completions`, and `/v1/models` for compatible clients.
- **Optional local telemetry:** Can retain aggregate token measurements without retaining prompt or tool content.
- **Standard-library runtime:** No third-party Python packages are needed to run the router.

> **Security:** Keep the router bound to loopback. Do not expose it directly to an untrusted network: this local service does not provide client authentication. Keep `.env`, `keys.txt`, `config.toml`, account caches, and `.fusion/` state private. Those local files are excluded from Git by default.

## Requirements

- Python 3.11 or later.
- The official Codex CLI, installed and signed in with ChatGPT.
- Optional: CC Switch if routing its Codex accounts.

## Setup

Clone the repository and copy the example configuration. The router looks for the native Codex executable on `PATH` or in the Windows npm installation; set `codex.executable` in `config.toml` if discovery fails.

```powershell
git clone https://github.com/mohammad-ahsan/codex-fusion-router.git
Set-Location codex-fusion-router
Copy-Item config.example.toml config.toml
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e .
```

Sign in using the official Codex CLI. The primary profile uses the normal Codex home. To sign into an optional secondary profile, use a separate shell:

```powershell
$env:CODEX_HOME = Join-Path $HOME '.codex-fusion-secondary'
& 'C:\path\to\codex.exe' login
```

Set `enabled = true` for that profile in `config.toml` after signing in.

## Start the router

```powershell
& .\.venv\Scripts\fusion-router.exe
# Or: & .\.venv\Scripts\python.exe -m fusion_router
# Or: & .\.venv\Scripts\python.exe router.py
Invoke-RestMethod http://127.0.0.1:8787/v1/models
```

The server defaults to `127.0.0.1:8787`. Use `FUSION_CONFIG`, `FUSION_HOST`, and `FUSION_PORT` to select the configuration file and local bind address. Binding to a non-loopback address is rejected.

## Use from Codex

Merge [codex-provider.example.toml](codex-provider.example.toml) into your Codex user configuration. To use a named profile, save it as `~/.codex/fusion.config.toml` and run `codex --profile fusion`.

Codex loads project instructions and skills, executes tools on the host, and applies its own sandbox and approvals. The router forwards Responses items and SSE events, including tool calls and their results. Keep HTTP transport enabled so Codex can replay input for follow-ups.

The gateway preserves the client's cache key and reuses the account and model during a turn. Replayed encrypted reasoning or compaction state pins both across turns. When the client requests encrypted reasoning, automatic routing for a new fast turn prefers models that support both low and deep effort so later turns can raise effort on the same model. A pinned model can use only the effort levels it advertises. New conversations prefer the eligible account with fewer active requests when routes are otherwise equivalent. The example uses Codex's local compaction. The gateway preserves compaction items and triggers in Responses streams where supported upstream. The tested ChatGPT upstream does not expose the legacy `/responses/compact` route. Set `gateway_auto_models = false` to pin the client model or `gateway_auto_effort = false` to keep its supported reasoning effort.

## Use from Codex

Start the router with the CC Switch cache configured and merge [codex-provider.example.toml](codex-provider.example.toml) into your Codex user configuration. Codex loads its project instructions and skills, runs tools on the host, and applies its own sandbox and approvals. The router forwards Responses items and SSE events, including tool calls and their results. Keep HTTP transport enabled so Codex can replay input for follow-ups.

To use a named user profile, save the example as `~/.codex/fusion.config.toml` and launch Codex with `codex --profile fusion`.

The gateway preserves the client's cache key and reuses the account and model during a turn. Replayed encrypted reasoning or compaction state pins both across turns. When the client requests encrypted reasoning, automatic routing for a new fast turn prefers models that support both low and deep effort so later turns can raise effort on the same model. A pinned model can use only the effort levels it advertises. New conversations prefer the eligible account with fewer active requests when routes are otherwise equivalent. The example uses Codex's local compaction. The gateway preserves compaction items and triggers in the Responses stream where supported upstream. The tested ChatGPT upstream does not expose the legacy `/responses/compact` route. Set `gateway_auto_models = false` to pin the client model or `gateway_auto_effort = false` to keep its supported reasoning effort.

When a task qualifies for strong routing and could use either medium or high effort, gateway fusion can use a configured fast model at its lowest supported effort to classify a short excerpt. Recognized high-risk tasks go directly to deep reasoning. Concurrent requests for the same session, prompt, account, and model share the classifier call. Failed, incomplete, or timed-out classifications fall back to high effort. A classifier rate limit or overload pauses classifier calls for that account while the main request proceeds. Set `gateway_fusion_enabled = false` to disable the extra call. Set `persist_usage_stats = true` to retain rolling output-token measurements in `.fusion/model-usage.json` across restarts, and `log_token_usage = true` to log token counts separately for inference and classification, including cache-write and reasoning counts when upstream provides them. These measurements are telemetry only. The statistics and logs retain no prompt text or tool data.

If the two most recent distinct finished tool results in a turn report failure, the gateway requests the model's highest advertised effort on the existing route without a classifier call. Tool results can carry exit status in plain text or a typed text part. Replayed results, pending results, and earlier user turns do not count toward escalation. A subsequent successful tool result clears the recovery signal. A client-supplied persistent reasoning deadline takes precedence over automatic effort. A classifier decision is cached only after a complete response.

Image input in messages and tool outputs requires a model that supports images. Older catalogs without modality metadata follow the App Server default for text and images. An explicit model pin still applies.

If an upstream stream ends before a valid terminal event, streaming callers receive an SSE error and non-streaming callers receive HTTP 502. An unreadable or malformed upstream compaction response also returns HTTP 502. An upstream `response.incomplete` event preserves the response, including available partial output and the reason it stopped. For HTTP 429 and 503, the router accepts seconds and HTTP dates in `Retry-After` and caps cooldowns at one hour. A main inference error can cool down the account and returns the retry window in seconds if the error reaches the client. An upstream `x-should-retry: false` on the main request stops failover.

Set `X-Fusion-Task` in the provider headers to select a configured task. Its bounded reference docs refresh on a new user turn and stay stable during tool calls for that turn. Configured checkpoint tasks also write local routing metadata, including whether the gateway received a fusion classification.

[Codex gateway requirements](https://learn.chatgpt.com/docs/enterprise/gateway-compatibility) · [Codex configuration](https://learn.chatgpt.com/docs/config-file/config-reference) · [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)

## Routing

Send stateless text requests to `POST /v1/responses` or `POST /v1/chat/completions`. Use `model: "auto"` for prompt-based routing or pass a model ID from `GET /v1/models` to pin the final call.

```powershell
Invoke-RestMethod http://127.0.0.1:8787/v1/responses -Method Post -ContentType application/json -Body (@{
    model = 'auto'
    input = 'Explain how this project routes requests.'
    metadata = @{ task = 'maintenance' }
} | ConvertTo-Json)
```

The gateway and text adapter score the current user task. A short continuation such as “Continue” uses the preceding substantive user request when it is present in the conversation. The score caps the contribution from word count, counts each complexity marker once, and gives extra weight to recognized high-risk work such as debugging a race condition or planning a schema migration. Recognized counting, sorting, and similar text operations score the instruction separately from the supplied text. Set `escalation_threshold` to tune when automatic routing selects the strong route.

The router discovers model IDs and quota windows from each signed-in profile. It skips unavailable or exhausted profiles, rotates least-recently-used eligible profiles for equivalent model choices, and uses lower reported usage to break ties. Configure optional model preference lists for fast, strong, and critique calls. Strong routes first prefer models that advertise deep reasoning. With empty lists, the account's default model breaks otherwise equivalent model choices. The text adapter prefers `high` effort, with `xhigh` and `max` as alternatives when the model advertises them.

Complex requests can run draft, critique, and final passes. If a draft or critique fails, the router attempts a direct final call. Text-adapter compaction preserves instructions and the latest message, then prioritizes the user request a continuation refers to when it fits in the character budget. Choose a configured task with `metadata.task` to include its current local documentation. Tasks with `checkpoint = true` write latest-success routing metadata under `.fusion/`. If a checkpoint write fails, the router logs the failure and still returns the answer.

Chat Completions and the native-profile-only fallback use the text adapter. App Server runs those ephemeral text turns in a temporary directory with read-only sandboxing. The CC Switch Responses gateway uses the upstream transport described above.

Protocol reference: [Official Codex App Server](https://learn.chatgpt.com/docs/app-server).

## Route with CC Switch sign-ins

To use the accounts maintained by CC Switch, add this section to `config.toml`. Set `enabled = false` in existing native profile sections if you want to route only through CC Switch accounts.

```toml
[cc_switch]
cache = "~/.cc-switch/codex_oauth_auth.json"
```

The router checks account availability and official model catalogs through the App Server external-auth protocol. It reads the latest cached access token for each connection. CC Switch owns refresh and sign-in. The router never writes the cache and keeps access tokens out of HTTP responses and logs.

## CC Switch account inventory

List account metadata from the local CC Switch Codex OAuth cache:

```powershell
& .\.venv\Scripts\python.exe router.py --cc-switch-accounts
```

Pass a cache path after the flag to use a different file. The output shows email, default account, and recorded expiry status. It does not expose credentials, verify live account state, or add routing profiles.

## Project layout

| Path | Responsibility |
| --- | --- |
| `fusion_router/cli.py` | Startup, configuration entry point, and inventory command |
| `fusion_router/http_server.py` | Loopback HTTP routes and SSE delivery |
| `fusion_router/gateway.py` | Responses requests, native tools, routing, and usage feedback |
| `fusion_router/signed_in.py` | App Server sessions, account discovery, quotas, and text routing |
| `fusion_router/protocol.py` | Prompt scoring, upstream errors, and SSE parsing |
| `fusion_router/turn_analysis.py` | Local prompt and tool-result signals for the current turn |
| `fusion_router/inventory.py` | Read-only CC Switch account metadata |
| `fusion_router/usage.py` | Optional local storage of aggregate token measurements |
| `fusion_router/compat.py` | Existing text and legacy adapter interfaces |

Run the package with `python -m fusion_router` or the installed `fusion-router` command. The existing `python router.py` launcher still works.

## Configuration and security notes

The example config defaults to loopback (`127.0.0.1`). The router rejects non-loopback binds; do not proxy or expose the service to untrusted clients without adding an appropriate authentication and network-security layer. The `.gitignore` excludes local credentials, `config.toml`, account caches, IDE settings, and runtime state. Review staged files before publishing.

## Project layout

| Path | Responsibility |
| --- | --- |
| `fusion_router/cli.py` | Startup, configuration entry point, and inventory command |
| `fusion_router/http_server.py` | Loopback HTTP routes and SSE delivery |
| `fusion_router/gateway.py` | Codex Responses gateway, routing, and usage feedback |
| `fusion_router/signed_in.py` | App Server sessions, account discovery, quotas, and text routing |
| `fusion_router/protocol.py` | Prompt scoring, upstream errors, and SSE parsing |
| `fusion_router/turn_analysis.py` | Local prompt and tool-result signals for the current turn |
| `fusion_router/inventory.py` | Read-only CC Switch account metadata |
| `fusion_router/usage.py` | Optional local storage of aggregate token measurements |
| `fusion_router/compat.py` | Existing text and legacy adapter interfaces |
| `tests/` | Standard-library regression and protocol tests |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The project is distributed under the [MIT License](LICENSE).

## Tests

```powershell
python -m unittest discover -s tests -v
```
