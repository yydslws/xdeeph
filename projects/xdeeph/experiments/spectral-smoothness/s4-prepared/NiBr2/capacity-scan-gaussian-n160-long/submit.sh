#!/bin/bash
set -euo pipefail
exec /share/lws/environments/deeph/bin/python /share/lws/projects/xdeeph/code/evaluation/spectral_s4.py submit --material NiBr2 --model capacity-scan-gaussian-n160-long "$@"
