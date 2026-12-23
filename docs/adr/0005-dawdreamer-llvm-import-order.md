# Import dawdreamer Before numba and librosa to Prevent Linux LLVM SIGSEGV

## Status
Accepted

`vibewhl/__init__.py` installs a lazy `sys.meta_path` import guard (`_DawdreamerLLVMImportGuard` via `_install_llvm_import_guard()`) at package import time. Whenever any module triggers an import of `numba`, `llvmlite`, or `librosa` before `dawdreamer` is loaded, the guard intercepts `find_spec()` and imports `dawdreamer` first so its bundled `libfaust` LLVM runtime initializes before `llvmlite`.

## Considered Options

- **Eager top-level `import dawdreamer` in `vibewhl/__init__.py`**: Guarantees load order, but adds ~100 ms startup latency to every lightweight CLI command (`vibewhl doctor`, `vibewhl --help`, `vibewhl.theory` imports) even when neither Faust nor `librosa`/`numba` is used.
- **Unprotected lazy imports in submodules**: If a user or test imports `vibewhl.instruments.sampler` or `vibewhl.core.transcription` (`librosa` → `numba`/`llvmlite`) before `dawdreamer` (bundled `libfaust` LLVM), the two LLVM runtimes collide on Linux and can trigger `SIGSEGV`.

## Consequences

- Zero eager LLVM startup penalty on lightweight imports and CLI commands, while guaranteeing crash-free coexistence of Faust JIT compilation and `librosa`/`numba` in the same process.
- Submodules that use `librosa` or `numba` remain lazily imported inside functions/methods, and `tests/test_architecture_contracts.py` verifies the load order in clean subprocesses for every AST-discovered `librosa`/`numba` importer.
