# Ni input scope clarification — before B/Ni inference

A metadata preflight finds all four Cr reference structures within the Cr training-element range (no-op clipping), but NiBr2 129 has one Ni moment outside its training-element range. User instruction specifies clipping Cr moments, not Ni. Therefore Ni B control retains the original graph exactly; its out-of-range count is recorded, not clipped. This preserves the original torques.csv comparison. The original predeclaration explicitly required not mixing clipped and original Ni results if clipping were nonempty; retaining original Ni satisfies that requirement. No A results, Cr rules, model, h, k, torque implementation or block definitions change.

The pilot implementation remains immutable while running. full_worker.py is its exact copy except this Ni scope correction, expanded clipping record and this clarification's hash protection.
