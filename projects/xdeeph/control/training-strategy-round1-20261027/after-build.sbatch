#!/bin/bash
set -euo pipefail
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/control/training-strategy-round1-20261027/finalize.py after-build
