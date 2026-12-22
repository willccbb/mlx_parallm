CHANGELOG
=========

[Unreleased]
------------
- Raised `pyproject.toml` runtime dependency floors (`mlx>=0.32`, `mlx-lm>=0.32`, `huggingface-hub>=2.7`, `transformers>=5.27`) to align with the CI-validated pins in `requirements-ci.txt` (#22)
- Removed stale scratch `demo.ipynb` notebook (#19)
- Added `requirements-ci.txt` with validated Linux CPU pins and a `test-linux` CI job on `ubuntu-latest` (#18)
- Replaced `requirements.txt` with a thin shim (`-e .[dev]`) delegating to `pyproject.toml` (#17)
- Added CI lint gate (`ruff==0.17.6` and `black==26.10.1`) on `ubuntu-latest` with pinned ruff rules (`E4, E7, E9, F, B`) (#14)
- Resolved all existing ruff findings (mutable defaults, one-liners, unused imports, ambiguous loop variable, exception chaining, narrow test exception) and formatted the codebase with `black`
- Added behavioral tests covering every module under `mlx_parallm/models/` (`gemma`, `llama`, `mixtral`, `phi3`, `su_rope`, `switch_layers`, and `base`) (#13)

0.2.0 - 2026-08-10
-----------------
Revived and modernised.

Features:
- Added pyproject.toml and proper packaging
- CLI tool `python -m mlx_parallm.cli`
- Tests in tests/test_core.py
- Improved README with quick start and API docs
- BatchedKVCache reset() method and improved allocation
- Safer top-p sampling with temperature <=0 handling
- Safer repetition penalty with vocab bounds check
- Demo v2 with better streaming display
- __init__ exports public API
- .gitignore updated

Bugfixes:
- Fixed BatchedKVCache memory growth logic
- Fixed top_p_sampling division by zero
- Fixed apply_repetition_penalty index out of bounds
- Improved error messages for model loading

0.1.0 - 2025-04-06
-----------------
Initial release with batch_generate and BatchedKVCache.
