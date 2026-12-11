#!/usr/bin/env bash
# Run every experiment used in the seminar (FEMNIST, 3,597 writers), then draw the figures.
# Usage: ./run_all.sh [quick]   ("quick" = 3 rounds / 1 epoch to check the pipeline)
# Full run: about 1h15 on an 8-core CPU.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
R=100; EP=5
if [[ "${1:-}" == "quick" ]]; then R=3; EP=1; fi

[[ -f data/femnist/meta.json ]] || $PY prepare_femnist.py   # one-time download (~200 MB)

$PY centralized.py --epochs "$EP"                                        # baseline
$PY fl_run.py --name natural      --partition natural --rounds "$R"      # exp 1-3: FedAvg, 35 clients/round
$PY fl_run.py --name iid          --partition iid     --rounds "$R"      # exp 2: same data, shuffled evenly
$PY fl_run.py --name natural_prox --partition natural --mu 0.01 --rounds "$R"   # exp 2: FedProx
$PY fl_run.py --name natural_c108 --partition natural --fraction 0.03 --rounds "$R"  # exp 3: 107 clients/round

$PY plots.py
