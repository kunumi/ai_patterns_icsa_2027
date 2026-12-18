#!/usr/bin/env bash
# RQ2: the same fault catalog on each framework, each in its own environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
E=external/eval-envs
"$E/gotp/bin/python"        scripts/eval/rq2/gotp_faults.py
"$E/gotp/bin/python"        scripts/eval/rq2/gotp_mutants.py > /dev/null
"$E/langchain/bin/python"   scripts/eval/rq2/langchain_faults.py
"$E/llmcontract/bin/python" scripts/eval/rq2/llmcontract_faults.py
python3 scripts/eval/rq2/aggregate.py > /dev/null
echo "tables/rq2.tex updated"
