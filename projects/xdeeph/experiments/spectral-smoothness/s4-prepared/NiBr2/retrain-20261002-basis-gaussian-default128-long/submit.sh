#!/bin/bash
set -euo pipefail
exec /share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/evaluation/spectral_s4.py submit --material NiBr2 --model retrain-20261002-basis-gaussian-default128-long "$@"
