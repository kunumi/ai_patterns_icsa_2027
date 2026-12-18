"""Run the RQ1/RQ3 grid: tasks x models x {none, gotp} x repetitions.

Each episode is a separate process (episode.py) in the gotp environment, with
its own temporary workspace; results are appended to data/eval/rq13_runs.jsonl
and the run resumes where it stopped.

Models come from EVAL_MODELS in .env (comma-separated aisuite ids). Default:
two families through OpenRouter, which needs only OPENROUTER_API_KEY.

    python3 scripts/eval/rq13/run.py            # real models
    python3 scripts/eval/rq13/run.py --smoke    # scripted model, checks the pipeline
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = ROOT / "external" / "eval-envs" / "gotp" / "bin" / "python"
EPISODE = ROOT / "scripts" / "eval" / "rq13" / "episode.py"
OUT = ROOT / "data" / "eval" / "rq13_runs.jsonl"
TASKS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
DEFAULT_MODELS = "openrouter:openai/gpt-4.1-mini,openrouter:anthropic/claude-haiku-4.5,openrouter:meta-llama/llama-3.3-70b-instruct,openrouter:meta-llama/llama-4-maverick,openrouter:qwen/qwen3-235b-a22b-2507,openrouter:deepseek/deepseek-chat-v3.1,openrouter:google/gemini-3.5-flash"


def read_env():
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return {**env, **{k: v for k, v in os.environ.items() if k.startswith(("EVAL_", "OPENROUTER", "OPENAI", "ANTHROPIC"))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reps", type=int, default=None)
    args = ap.parse_args()
    env = read_env()
    models = ["scripted:any"] if args.smoke else env.get("EVAL_MODELS", DEFAULT_MODELS).split(",")
    reps = args.reps or int(env.get("EVAL_REPS", "3"))
    if not args.smoke:
        need = {m.split(":", 1)[0] for m in models}
        missing = [p for p in need if not env.get(f"{p.upper()}_API_KEY")]
        if missing:
            sys.exit(f"missing keys in .env: {', '.join(p.upper() + '_API_KEY' for p in missing)}")
    out = OUT.with_name("rq13_smoke.jsonl") if args.smoke else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["model"], r["condition"], r["rep"]))
    grid = [(t, m.strip(), c, r) for m in models for t in TASKS for c in ("none", "gotp") for r in range(reps)]
    todo = [g for g in grid if g not in done]
    print(f"{len(grid)} episodes, {len(todo)} to run -> {out.relative_to(ROOT)}")
    for i, (t, m, c, r) in enumerate(todo, 1):
        cmd = [str(PY), str(EPISODE), "--task", t, "--model", m, "--condition", c, "--rep", str(r)]
        if args.smoke:
            cmd.append("--smoke")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
        if not lines:
            print(f"[{i}/{len(todo)}] {t} {m} {c} {r}: FAILED\n{proc.stderr[-800:]}")
            continue
        rec = json.loads(lines[-1])
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i}/{len(todo)}] {t} {m} {c} r{r}: {rec['status'][:40]} "
              f"done={rec['completed']} viol={rec['executed_violations']} vetoes={len(rec['vetoes'])} "
              f"calls={rec['model_calls']}")


if __name__ == "__main__":
    main()
