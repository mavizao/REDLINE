## What this changes

<!-- One or two sentences. Link the issue it addresses, if any (Fixes #123). -->

## How it was validated

<!-- Hardware (GPU + ROCm version), model, and what you ran: tests, benchmarks, before/after numbers. -->

- [ ] CPU-only contract tests pass (`PYTHONPATH=. pytest -q tests/test_server_anthropic.py tests/test_server_openai.py tests/test_cli_zero_to_serving.py`)
- [ ] Output stays lossless: no change to numerical results, or the change is explained against [NUMERICAL-CONTRACT.md](../NUMERICAL-CONTRACT.md)
- [ ] Performance claims come with before/after numbers on the same hardware

## Notes for the reviewer

<!-- Anything non-obvious: trade-offs, follow-ups, parts you are unsure about. -->
