# Compatibility Entrypoints

Compatibility only; no independent implementation. All new callers must use
training/, evaluation/, lifecycle/, analysis/ and common/ directly.

No code-level forwarding wrappers currently need retention: active callers use
current entrypoints. Historical experiment-local forwarding scripts stay inside
their existing execution bundles and forward to current evaluation modules.
code/CrI3 and code/NiBr2 remain asset/index aliases because current lifecycle
migration reads their historical run indexes; their payload links stay protected.
