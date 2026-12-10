# CLAUDE.md

These guidelines favour caution over speed. Use judgment for trivial tasks.

## 1. Think Before Coding

State assumptions and trade-offs. If multiple interpretations matter, present them
and ask. Name uncertainty instead of hiding it. Prefer the simpler approach.

## 2. Simplicity First

Implement the minimum that solves the request. Avoid speculative features,
configurability, single-use abstractions and handling impossible cases. If the
same design can be made materially simpler, simplify it.

## 3. Surgical Changes

Touch only what the request requires and match existing style. Preserve unrelated
code and comments; report unrelated issues rather than fixing them incidentally.
Remove only imports, variables and functions made obsolete by your own changes.

## 4. Goal-Driven Execution

State a short plan pairing each step with a verification check. For a bug, reproduce
it before fixing it. For validation, exercise invalid inputs. For a refactor, run
the same checks before and after. Verify each goal before calling it complete.

## Atlas Compute Evidence

Keep the inference path independent of optional compiler and training tools.
Check generated code against an independent implementation. Report CPU process
tests, offline PTX compilation and measured GPU execution as separate evidence.
