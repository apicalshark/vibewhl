# Import dawdreamer Before numba and librosa to Prevent Linux LLVM SIGSEGV

## Status
Accepted

`vibewhl/__init__.py` eagerly imports `dawdreamer` before any submodule that imports `librosa` or `numba`.

## Considered Options

- **Lazy imports in `instruments/`**: If a user or test imports `vibewhl.instruments.sampler` (`librosa` → `numba`/`llvmlite`) before `dawdreamer` (bundled `libfaust` LLVM), the two LLVM runtimes collide on Linux and can trigger `SIGSEGV`.

## Consequences

- Slightly higher initial `import vibewhl` latency (~100 ms) in exchange for crash-free coexistence of Faust JIT compilation and `librosa` in the same process.
