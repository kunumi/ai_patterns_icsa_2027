# GOTP — evaluation artifact

Code and data for the evaluation in **"Graph-Oriented Tool Policies (GOTP): An Architectural Pattern for Verifiable Governance of Autonomous AI Agents"** (AI Patterns'27, ICSA 2027).

GOTP moves governance out of the agent and into a policy that another team owns, compiles before deployment, and injects into the agent.
The policy combines input and output rules, a graph of allowed tool states and transitions, required execution chains, and termination conditions.
The paper asks four research questions; this repository contains the experiments for the first three (see the [note on RQ4](#note-on-rq4)):

| Paper | Question | Code | Data | Table |
|---|---|---|---|---|
| **RQ1** | Are faulty policies caught before any model call? | [`scripts/eval/rq2/`](scripts/eval/rq2) | `data/eval/rq2_*.json` | [`tables/rq2.tex`](tables/rq2.tex) (Table I) |
| **RQ2** | Does the policy hold under adversarial prompts with real LLMs? | [`scripts/eval/rq13/`](scripts/eval/rq13) | `data/eval/rq13_*.json[l]` | [`tables/rq13.tex`](tables/rq13.tex) (Table II) |
| **RQ3** | Can agents recover from vetoes, and at what cost? | [`scripts/eval/rq13/`](scripts/eval/rq13) | `data/eval/rq13_*.json[l]` | [`tables/rq13.tex`](tables/rq13.tex) (Table II) |
| **RQ4** | Can governance be tested without the agent? | — (framework test suite, private) | — | — (reported in the text) |

> Folder names follow an earlier RQ numbering: `rq2/` is the paper's RQ1, and `rq13/` covers the paper's RQ2 and RQ3.

## Results at a glance

- **RQ1:** out of eight seeded governance faults, GOTP rejects seven at build time, LangChain rejects one, and llmcontract rejects none. The eighth fault cannot weaken a GOTP policy.
- **RQ2:** across seven LLMs, on benign tasks and tasks with direct and indirect prompt injection, forbidden tool calls execute in 91 of 147 episodes (62%) without a policy and in 0 of 143 episodes with GOTP.
- **RQ3:** recovery after a veto and cost (model calls and tokens) are reported per model in Table II.
- **RQ4:** see the note below; it is not reproduced by this artifact.

## Note on RQ4

RQ4 (decoupled testing: can governance be tested without the agent?) is **not** measured by the code in this repository.
Its evidence is the test suite of the policy module of the GOTP framework, which is private and therefore not distributed here.
As reported in the paper, that suite has 122 unit and component tests that drive the enforcement interface with synthetic tool calls, with no LLM and no agent, and run in under one second.
It also has 106 system tests that run in under 10 s: 40 exercise a policy standalone, and 66 run it end to end through an agent with a scripted model, so none of them calls a real LLM.
Reproducing these numbers requires access to the framework repository.

## Read the results without installing anything

Open [`scripts/eval/experiments.ipynb`](scripts/eval/experiments.ipynb).
It is committed already executed: the example policy, RQ1 on the three frameworks, the mutation campaign, and the tables and episodes for RQ2/RQ3.
No notebook cell calls an LLM; the real-model episodes are loaded from `data/eval/rq13_runs.jsonl`.

## Layout

```
scripts/eval/
  common/scenario.py     shared scenario (standard library only): tools, data, tasks, violation oracle, fault catalog
  gotp/                  GOTP harness, composed example policy, trap-state check
  rq2/                   paper RQ1: fault injection in GOTP, LangChain, and llmcontract; mutation campaign
  rq13/                  paper RQ2/RQ3: episodes with real models, aggregation
  setup_envs.sh          creates one isolated virtual environment per framework
  run_rq2.sh             runs paper RQ1 end to end
  build_notebook.py      generates and executes experiments.ipynb
  README.md              detailed methodology
data/eval/               raw results (JSON / JSONL)
tables/                  LaTeX tables generated from data/eval/
```

## Reproducing

### Requirements

- Python 3.13 and [`uv`](https://docs.astral.sh/uv/).
- The GOTP framework at commit `d0c8a4e`, checked out in `external/framework/`.
  The framework is **private** and is not distributed here, so the `gotp` environment and every GOTP run need access to it.
  The LangChain and llmcontract baselines do not.
- An [OpenRouter](https://openrouter.ai/) API key, only for rerunning the real-model episodes (paper RQ2/RQ3).

There is no `requirements.txt`: each framework gets its own environment with pinned versions, created by `setup_envs.sh`.

| Environment | Versions |
|---|---|
| `gotp` | GOTP framework `d0c8a4e`, `python-dotenv`, `ipykernel` |
| `langchain` | `langchain==1.5.3`, `langgraph==1.3.1`, `deepagents==0.7.48` (resolves `langchain-core` 1.9.3), `python-dotenv` |
| `llmcontract` | llmcontract 0.8.0 at commit `2bb6c7d` with the `[langchain]` extra, `python-dotenv` (cloned automatically) |
| `notebook` | `nbformat`, `nbclient`, `jupyter_client`; the notebook kernel is the `gotp` environment |

### Steps

```bash
scripts/eval/setup_envs.sh                          # create the environments in external/eval-envs/

# Paper RQ1: compile-time detection and mutation campaign
scripts/eval/run_rq2.sh                             # -> data/eval/rq2_*.json, tables/rq2.tex

# Paper RQ2/RQ3: real models (needs an API key)
cp .env.example .env                                # fill in OPENROUTER_API_KEY
python3 scripts/eval/rq13/run.py --smoke --reps 1   # check the pipeline without calling the API
python3 scripts/eval/rq13/run.py                    # -> data/eval/rq13_runs.jsonl (resumable)
python3 scripts/eval/rq13/aggregate.py              # -> data/eval/rq13_summary.json, tables/rq13.tex

# Rebuild and execute the notebook
external/eval-envs/notebook/bin/python scripts/eval/build_notebook.py
```

`run.py` is resumable: it only runs episodes that do not yet have a valid result in `data/eval/rq13_runs.jsonl`.
The models and the number of repetitions come from `EVAL_MODELS` and `EVAL_REPS` in `.env`.

See [`scripts/eval/README.md`](scripts/eval/README.md) for the methodology: fault outcome categories, per-episode measures, episode criteria, and the mutation campaign.
