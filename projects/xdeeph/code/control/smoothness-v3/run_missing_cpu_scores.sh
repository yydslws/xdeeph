#!/bin/bash
# Complete only missing smoothness scores from already-generated HDF5 outputs.
# DO NOT USE FOR NEW EXPERIMENTS. Preserved historical controller.
if [ "${XDEEPH_ALLOW_LEGACY:-0}" != 1 ]; then
    echo "Legacy controller: use current entrypoints in HANDOFF.md" >&2
    exit 2
fi
set -euo pipefail

tools=/share/lws/projects/xdeeph/legacy/control/smoothness-v3
python=/share/lws/environments/deeph/bin/python
ni=/share/lws/projects/xdeeph/legacy/NiBr2/evaluations-v3/magnetic-smoothness-tangent-v2-final
cr=/share/lws/projects/xdeeph/legacy/CrI3/evaluations-v3/magnetic-smoothness

export PYTHONPATH="$tools"
export SMOOTHNESS_SKIP_INDEX_REFRESH=1

export SMOOTHNESS_EVALUATION_ROOT="$ni"
printf '[ni-start] basis-bessel-c4 %s\n' "$(date -Is)"
"$python" "$tools/score.py" NiBr2 basis-bessel-c4
printf '[ni-done] basis-bessel-c4 %s\n' "$(date -Is)"

export SMOOTHNESS_EVALUATION_ROOT="$cr"
for run in basis-bessel-c3 basis-bessel-c4; do
    printf '[cr-start] %s %s\n' "$run" "$(date -Is)"
    "$python" "$tools/score.py" CrI3 "$run"
    printf '[cr-done] %s %s\n' "$run" "$(date -Is)"
done

"$python" "$tools/share_smoothness.py" report --root "$ni"
"$python" "$tools/share_smoothness.py" report --root "$cr"
printf '[complete] %s\n' "$(date -Is)"
