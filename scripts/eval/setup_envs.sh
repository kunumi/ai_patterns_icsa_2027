#!/usr/bin/env bash
# Creates one isolated environment per framework (no packages are shared).
#   gotp        -> framework at the commit in external/framework/.commit
#   langchain   -> langchain 1.5.3, langgraph 1.3.1, deepagents 0.7.48
#   llmcontract -> llmcontract 0.8.0 (commit 2bb6c7d) + the [langchain] extra
#   notebook    -> only nbformat/nbclient; the notebook kernel is the gotp environment
set -euo pipefail
cd "$(dirname "$0")/../.."
E=external/eval-envs
[ -d external/llmcontract ] || git clone https://github.com/chrisbartoloburlo/llmcontract external/llmcontract
git -C external/llmcontract checkout -q 2bb6c7d
for e in gotp langchain llmcontract; do uv venv -q --allow-existing -p 3.13 "$E/$e"; done
uv pip install -q -p "$E/gotp/bin/python" -e external/framework python-dotenv
uv pip install -q -p "$E/langchain/bin/python" "langchain==1.5.3" "langgraph==1.3.1" "deepagents==0.7.48" python-dotenv
uv pip install -q -p "$E/llmcontract/bin/python" -e "external/llmcontract[langchain]" python-dotenv
uv venv -q --allow-existing -p 3.13 "$E/notebook"
uv pip install -q -p "$E/notebook/bin/python" nbformat nbclient jupyter_client
uv pip install -q -p "$E/gotp/bin/python" ipykernel
"$E/gotp/bin/python" -m ipykernel install --prefix "$PWD/$E/notebook" --name gotp --display-name "GOTP (framework d0c8a4e)" 2>/dev/null
