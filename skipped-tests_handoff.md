# Skipped Tests Handoff

## Goal

Run the previously skipped tests and resolve failures so the opt-in suite passes without skips.

## Completed

- Built the repository-pinned llama.cpp revision (`7b923e60af99239b876f33c192b736623ab573cf`) with the MSVC CPU backend. The resulting ignored build artifacts are under `llama.cpp/build/bin`.
- Added `CLI_SUMMARISER_PORT` support for the local model server, health check, model metadata lookup, and chat requests. The default remains port `8080`.
- Port `8080` is occupied by Burp Suite in this environment, so the real-model run used port `18081`.
- Ran the timing tests and the real-model E2E pipeline successfully.

## Verification

- `uv run pytest --run-perf test/performance/test_timing_report.py -q -s` — 2 passed.
- `CLI_SUMMARISER_PORT=18081 uv run pytest --run-e2e --run-perf -q -rs` — 281 passed, no skips. `NO_PROXY` and `no_proxy` included `127.0.0.1,localhost` for the local server.
- The E2E run used the existing `models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` model and exercised summarisation, persistence, question answering, and the answer cache.

Running pytest without the opt-in flags still intentionally skips the E2E and timing tests. The full opt-in command above enables all three.

## Files changed for this task

- `src/cli_summariser/llm.py` — port-aware server and endpoint defaults.
- `src/cli_summariser/chunking.py` — port-aware model metadata lookup.
- `src/cli_summariser/query.py` — uses the shared port-aware chat URL.
- `test/test_chunking.py`, `test/test_llm.py`, `test/test_query.py` — assert against configured endpoint defaults.
- `skipped-tests_handoff.md` — records the completed work and verification.

Other existing worktree edits and notes were left untouched.
