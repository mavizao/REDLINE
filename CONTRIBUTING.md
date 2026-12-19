# Contributing to REDLINE

REDLINE is open source under the [Apache-2.0](LICENSE) license: you are free to use it, fork it, modify it and ship your own builds. Suggestions, bug reports and pull requests are welcome. Changes reach `main` only through review and merge by the maintainer.

## Reporting bugs

Open an issue with the **Bug report** form and fill in the GPU, ROCm version, model, REDLINE commit and the steps to reproduce. Reports without a way to reproduce are hard to act on.

Security issues go through **Security → Report a vulnerability**, never through a public issue.

## Suggesting changes

For anything larger than a small fix, open an issue first describing the problem and the idea, so the approach can be agreed on before you spend time on it.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep each pull request focused on one change.
3. Run the CPU-only contract tests:

   ```bash
   CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
     PYTHONPATH=. pytest -q tests/test_server_anthropic.py tests/test_server_openai.py tests/test_cli_zero_to_serving.py
   ```

4. REDLINE is lossless by design. A change must not alter numerical output unless it is explicitly justified against [NUMERICAL-CONTRACT.md](NUMERICAL-CONTRACT.md).
5. Performance changes need before/after numbers measured on the same hardware, in the format of [BENCHMARKS.md](BENCHMARKS.md).
6. Fill in the pull request template.

By submitting a contribution you agree that it is licensed under Apache-2.0, the same license as the project.
