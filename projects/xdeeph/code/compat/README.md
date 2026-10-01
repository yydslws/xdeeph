# Compatibility Entrypoints

Compatibility only; no independent implementation. All new callers must use
training/, evaluation/, run_management/, analysis/ and common/ directly.

The old capacity-named scripts and lifecycle/experiment_lifecycle.py remain as
thin forwards at their original paths for submitted jobs and historical callers.
Historical experiment-local forwarding scripts also remain in place.
There is one implementation for each script. code/CrI3 and code/NiBr2 link to
historical research files used by the run manager; these files stay protected.
