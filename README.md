<div align="center">

# QEMem: From Relevant Memories to Sufficient Evidence

[![Framework](https://img.shields.io/badge/Framework-QEMem-success?style=for-the-badge)](#overview)
[![Memory](https://img.shields.io/badge/Task-Long--Term%20Agent%20Memory-orange?style=for-the-badge)](#overview)
[![Focus](https://img.shields.io/badge/Focus-Evidence%20Sufficiency-blueviolet?style=for-the-badge)](#key-features)
[![Code](https://img.shields.io/badge/Code-Research%20Implementation-black?style=for-the-badge)](#repository-layout)

<p align="center">
  <b>QEMem</b> — <i>Rethinking Memory Utilization in LLM Agents</i>
</p>

<p align="center">
  A query-specific evidence construction framework that bridges the gap between retrieving individually relevant memories and assembling collectively sufficient, source-grounded evidence for long-term agent reasoning.
</p>

<p align="center">
  <a href="#repository-layout"><b>Code</b></a> •
  <a href="#overview"><b>Overview</b></a> •
  <a href="#abstract"><b>Abstract</b></a> •
  <a href="#key-features"><b>Key Features</b></a> •
  <a href="#datasets"><b>Datasets</b></a> •
  <a href="#environment-setup"><b>Setup</b></a> •
  <a href="#running-the-code"><b>Run</b></a> •
  <a href="#citation"><b>Citation</b></a>
</p>

</div>

---

## Overview

Long-term memory is essential for LLM agents operating across extended interactions, enabling them to preserve past experiences and recover information beyond the immediate context window. Recent memory systems have made substantial progress in memory extraction, consolidation, organization, and retrieval. However, an important question remains: **Does retrieving relevant memories necessarily provide enough evidence to answer a query?**

We identify this fundamental challenge as the **Relevance–Sufficiency Gap**. Individual memory records can be highly relevant to a question while collectively failing to provide the information needed for a complete answer. Supporting facts may be scattered across different interaction sessions, obscured by abstract memory representations, or disconnected from the relationships required for multi-hop reasoning and aggregation.

The underlying limitation is that **memory relevance is assessed at the level of individual records, whereas evidence sufficiency depends on their collective support for a specific query**.

To address this challenge, we introduce **QEMem**, a framework that shifts long-term memory utilization from retrieving relevant memories toward constructing **Query-Specific Evidence Sets**. QEMem identifies complementary evidence, makes its relationship to the query explicit, preserves source provenance, and selectively recovers missing information.

QEMem operates through three complementary mechanisms:

- **Query-Guided Evidence Discovery** identifies the information requirements of a query and retrieves complementary evidence across episodic memories, semantic facts, and original conversation turns through multi-granular retrieval.
- **Source-Grounded Evidence Reification** transforms retrieved information into structured *ViewCards*, explicitly representing query-relevant claims, evidential relations, source quotations, and temporal information while enabling source-level verification.
- **Sufficiency-Guided Evidence Refinement** assesses whether the assembled evidence addresses the query's information requirements, identifies unresolved information gaps, and selectively retrieves additional evidence through a closed-loop refinement process.

QEMem operates on existing memory stores without modifying how memories are originally formed, providing a complementary approach to memory organization and management.

---

## Abstract

> Long-term memory enables LLM agents to reuse past experiences, yet retrieving relevant memories does not necessarily provide sufficient evidence for answering a query. Essential information may remain fragmented across memory records, obscured by abstraction, or disconnected from the relations required for reasoning.
>
> We identify this **relevance–sufficiency gap** and propose **QEMem**, a framework that reformulates memory utilization as the construction of **query-specific evidence sets**, shifting the focus from individual retrieval relevance to collective evidential support.
>
> QEMem integrates three complementary mechanisms: query-guided discovery retrieves evidence across multiple memory granularities; source-grounded reification organizes it into structured ViewCards with explicit evidential roles and source references; and sufficiency-guided refinement selectively recovers missing information.
>
> QEMem operates on existing memory stores without modifying memory formation, enabling query-specific evidence construction to complement existing memory organization and management.

---

## Key Features

- **From Memory Relevance to Evidence Sufficiency**  
  QEMem addresses the relevance–sufficiency gap by assembling query-specific evidence sets whose complementary facts collectively support an answer. It operates on existing memory stores without changing memory formation.

- **Query-Guided Multi-Granular Evidence Discovery**  
  QEMem identifies the query's information requirements and combines dense and lexical retrieval across episodic memories, semantic facts, and original conversation turns to recover evidence scattered across sessions and abstraction levels.

- **Source-Grounded Evidence Reification**  
  QEMem organizes retrieved information into structured ViewCards with explicit claims, evidential relations, source quotations, and temporal information. Quote verification and temporal normalization make the supporting evidence inspectable and traceable to its sources.

- **Closed-Loop Sufficiency-Guided Refinement**  
  QEMem assesses whether the current evidence addresses the query's information needs, identifies unresolved gaps, and generates targeted follow-up queries to recover missing facts before answering.

---

## Repository Layout

```text
.
├── README.md
├── pyproject.toml              # Distribution metadata and package discovery
├── requirements.txt           # Pinned dependencies
├── memory_pipeline/           # QEMem query-time implementation
│   ├── pipeline.py            # MemoryPipeline, Config, ViewCards, and prompts
│   ├── store.py               # Postgres/JSON readers and dense/BM25 indexes
│   ├── llm.py                 # OpenAI-compatible calls, retries, and usage accounting
│   ├── settings.py            # Shared model, endpoint, and credential configuration
│   ├── run.py                 # LoCoMo answer generation
│   └── evaluate.py            # LLM-judge accuracy, F1, and BLEU-1
├── nemori/                    # Included NEMORI memory construction code
│   └── LICENSE                # Upstream MIT license
├── configs/
│   └── memory.json            # Memory-construction configuration
├── tools/
│   ├── build_memory.py        # Build the LoCoMo memory store
│   ├── embed_server.py        # OpenAI-compatible embedding server
│   └── export_store.py        # Export Postgres memories to JSON
├── scripts/
│   ├── start_embed.sh         # Start the embedding server on one GPU
│   ├── build_memory.sh        # Build memories with the supplied configuration
│   └── run_locomo.sh          # Generate answers and evaluate them
├── docker/
│   └── init-extensions.sql    # Postgres initialization
└── docker-compose.yml        # Postgres and Qdrant services
```

The distribution is named `qemem`; the Python package is `memory_pipeline`. The package, `MemoryPipeline` class, and `MEMORY_*` environment variables use method-independent names.

Datasets, model weights, memory stores, and experiment outputs are not bundled. Local runs create `outputs/`, `cache/`, and `logs/`; Docker stores database contents in named volumes.

---

## Datasets

### LoCoMo

Obtain `locomo10.json` from the official [LoCoMo repository](https://github.com/snap-research/locomo). The paper uses dataset commit `3eb6f2c`. Place the file at:

```text
dataset/locomo10.json
```

The examples below use this relative path. You may supply another path through `--data` or the first argument of the shell helpers.

Keep the original conversation order when building memories and running evaluation: conversation index `i` is part of the memory-store user ID `<speaker_a>_<i>`. Use `--conv-ids` or `--qids` to select a subset without rewriting the dataset.

The released runner evaluates categories 1–4 and skips category 5. Memory construction reads the conversations, not the QA annotations. Gold answers, gold evidence, and question-category labels are not passed to the query-time answering pipeline.

---

## Environment Setup

Use **Python 3.11** in a clean environment. Memory construction requires Docker Compose for Postgres and Qdrant. The default embedding server requires a CUDA-capable GPU; Qwen3-Embedding-4B in bf16 uses approximately 10 GB of GPU memory.

### Option 1: Conda

```bash
conda create -n qemem python=3.11 -y
conda activate qemem
pip install -r requirements.txt
pip install -e . --no-deps
```

### Option 2: venv

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

Prepare the tokenizer resources used by BLEU evaluation:

```bash
python -m nltk.downloader punkt punkt_tab
```

### Environment Variables

Memory construction, query-time reasoning, and scoring use an **OpenAI-compatible chat completion service**. Configure the service URL, API key, and model name supplied by your chosen provider or local inference server:

```bash
export LLM_BASE_URL="http://127.0.0.1:8000/v1"
export LLM_API_KEY="local"
export LLM_MODEL="your-model-name"

export EMBEDDING_BASE_URL="http://127.0.0.1:18080/v1"
export EMBEDDING_API_KEY="local"
export DATABASE_URL="postgresql://nemori:nemori@127.0.0.1:15432/nemori"
export QDRANT_URL="127.0.0.1"
export QDRANT_PORT="16333"
export MEMORY_STORE="postgres"
export MEMORY_AGENT_ID="locomo"
```

For a hosted service, replace `LLM_BASE_URL` with its API base URL and `LLM_API_KEY` with your credential. Use the exact model identifier exposed by that endpoint. The base URL should include the API version path (for example, `/v1`), without `/chat/completions`. For a local server without authentication, `local` is a placeholder key.

`OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL` are accepted as fallback names. Shell helpers use exported variables. No model is hardcoded: set `LLM_MODEL` before running the pipeline.

The default embedding model is `Qwen/Qwen3-Embedding-4B`. To use a local copy, set a relative model directory before starting the server:

```bash
export EMBED_MODEL="./models/Qwen3-Embedding-4B"
```

Use the same embedding model for memory construction and query-time retrieval. `LLM_MODEL` selects the memory-construction model and the default query-time model; `MEMORY_LLM_MODEL` can override the query-time model, and `MEMORY_JUDGE_MODEL` can select a separate judge. All three models must be available at the configured `LLM_BASE_URL`.

---

## Running the Code

Run all commands from the repository root, with the environment above activated.

### 1. Smoke Check

Check the installed entrypoints and shell syntax before launching a benchmark:

```bash
python -m memory_pipeline.run --help
python -m memory_pipeline.evaluate --help
python tools/build_memory.py --help
bash -n scripts/start_embed.sh scripts/build_memory.sh scripts/run_locomo.sh
```

These checks do not launch memory construction or benchmark inference.

### 2. Start the Embedding Server

```bash
GPU=0 bash scripts/start_embed.sh
```

The server runs in the background and writes to `logs/embed_server.log`. Wait until the endpoint responds before building memories:

```bash
curl --fail --silent --show-error \
  http://127.0.0.1:18080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": ["embedding readiness check"]}'
```

The endpoint is OpenAI-compatible. `GPU`, `EMBED_MODEL`, and `EMBED_PORT` configure the helper; if you change the port, update `EMBEDDING_BASE_URL` as well.

### 3. Build LoCoMo Memories

Start the database services:

```bash
docker compose up -d
docker compose ps
docker compose exec -T postgres pg_isready -U nemori -d nemori
```

Once Postgres and Qdrant are ready, build the memory store:

```bash
bash scripts/build_memory.sh ./dataset/locomo10.json
```

The helper uses `configs/memory.json`, builds memories with `LLM_MODEL`, and writes them under `agent_id=locomo`. Logs are saved to `logs/build_memory.log`. A custom configuration may explicitly set `llm_model`, `llm_base_url`, or `llm_api_key`; omitted fields use the shared environment settings. Keep credentials in environment variables rather than configuration files.

To select a configuration or reduce construction concurrency:

```bash
BUILD_WORKERS=2 bash scripts/build_memory.sh \
  ./dataset/locomo10.json ./configs/memory.json
```

The equivalent Python entrypoint is:

```bash
python tools/build_memory.py \
  --data ./dataset/locomo10.json \
  --config ./configs/memory.json \
  --batch-size 1 \
  --max-workers 10
```

Build the store once and reuse it across answering backbones. QEMem reads this store without rewriting the stored memories.

### 4. Evaluate on LoCoMo

Run generation and evaluation with the configured service:

```bash
bash scripts/run_locomo.sh ./dataset/locomo10.json outputs/default
```

To use different answering and judge models at the same endpoint while reusing the store:

```bash
MEMORY_LLM_MODEL="your-answer-model-name" \
MEMORY_JUDGE_MODEL="your-judge-model-name" \
  bash scripts/run_locomo.sh ./dataset/locomo10.json outputs/alternate_model
```

The helper generates answers and then scores them with `MEMORY_JUDGE_MODEL`. If no judge override is set, it uses the answering model. Set a fixed judge explicitly when comparing answering models.

To run selected conversations, pass their sample IDs as the third argument:

```bash
bash scripts/run_locomo.sh \
  ./dataset/locomo10.json outputs/subset conv-26,conv-41
```

For a small pilot or separate generation and scoring steps:

```bash
python -m memory_pipeline.run \
  --data ./dataset/locomo10.json \
  --out outputs/pilot/results.json \
  --qids conv-26:0,conv-26:5 \
  --concurrency 2

python -m memory_pipeline.evaluate \
  --input outputs/pilot/results.json \
  --output outputs/pilot/metrics.json \
  --data ./dataset/locomo10.json \
  --judge-model "your-judge-model-name"
```

Useful runner options:

```text
--conv-ids conv-26,conv-41    Select conversations by sample ID
--qids conv-26:0,conv-26:5    Select questions by sample ID and QA index
--concurrency 2             Limit questions answered in parallel
--agent-id locomo            Select the Postgres memory-store agent
--store postgres            Select postgres or json
--store-json memory.json    Supply a JSON memory export
--cfg plan=false            Override a Config field for this run
--overwrite                 Ignore existing answers instead of resuming
```

Each output directory contains:

```text
outputs/default/
├── config.json             # CLI arguments and effective pipeline configuration
├── results.json            # Answers, source traces, usage, and latency
├── usage.json              # Generation usage and estimated cost
└── metrics.json            # Per-question and aggregate judge/F1/BLEU-1 scores
```

Runs resume from successful answers already present in `results.json`. Use a separate output directory when changing the backbone, store, or configuration, or pass `--overwrite` to the Python runner.

The scorer reports LLM-judge accuracy, token-level F1, and BLEU-1 for categories 1–4. Judge results are cached in `cache/judge/`. When calling the scorer directly, pass `--judge-model` explicitly to keep the judge fixed across backbones.

### 5. Use a JSON Memory Store

Export the constructed Postgres store:

```bash
python tools/export_store.py \
  --agent-id locomo \
  --out memory.json

export MEMORY_STORE="json"
export MEMORY_STORE_JSON="./memory.json"

bash scripts/run_locomo.sh ./dataset/locomo10.json outputs/json_store
```

The JSON backend does not require Postgres or Qdrant during query-time evaluation. It still requires the embedding endpoint and LLM access. The export format is documented in `memory_pipeline/store.py`.

### 6. Run Ablations

The final hyperparameters are defined in `memory_pipeline/pipeline.py::Config`. Override individual fields with `--cfg`:

```bash
python -m memory_pipeline.run \
  --data ./dataset/locomo10.json \
  --out outputs/no_plan/results.json \
  --cfg plan=false

python -m memory_pipeline.run \
  --data ./dataset/locomo10.json \
  --out outputs/no_cards/results.json \
  --cfg cards=false
```

Score each result file with `python -m memory_pipeline.evaluate`, specifying the same judge model used for the main runs.

---

## Runtime Switches

The most commonly used environment variables are:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible API base URL; fallback: `OPENAI_BASE_URL` |
| `LLM_API_KEY` | `local` | Service API key; fallback: `OPENAI_API_KEY` |
| `LLM_MODEL` | Unset; required for the default workflow | Shared model identifier; fallback: `OPENAI_MODEL` |
| `MEMORY_LLM_MODEL` | `LLM_MODEL` | Optional query-time planner, evidence constructor, and answer model |
| `MEMORY_JUDGE_MODEL` | Answering model | Judge model; `--judge-model` takes precedence in the scorer |
| `MEMORY_LLM_CONCURRENCY` | `16` | Maximum simultaneous query-time chat requests |
| `MEMORY_QA_CONCURRENCY` | `14` | Parallel questions in the shell helper; direct CLI defaults to `12` |
| `MEMORY_LLM_TIMEOUT` | `300` | LLM request timeout in seconds |
| `MEMORY_LLM_RETRIES` | `8` | Retry setting for transient LLM failures |
| `MEMORY_PRICE_IN` / `MEMORY_PRICE_OUT` | `0` / `0` | Optional cost-reporting rates per million input/output tokens |
| `MEMORY_STORE` | `postgres` | Memory backend: `postgres` or `json` |
| `MEMORY_STORE_JSON` | Unset | Path to the JSON memory export |
| `MEMORY_AGENT_ID` | `locomo` | Agent ID used by the Postgres reader |
| `DATABASE_URL` | Local Postgres connection shown above | Database used for construction, export, and Postgres retrieval |
| `EMBEDDING_BASE_URL` | `http://127.0.0.1:18080/v1` | OpenAI-compatible embedding endpoint |
| `EMBEDDING_API_KEY` | `local` in the construction helper | API key for memory-construction embedding calls |
| `EMBED_MODEL` | `Qwen/Qwen3-Embedding-4B` | Embedding model identifier or local directory |
| `EMBED_PORT` / `GPU` | `18080` / `0` | Embedding server port and GPU selected by the helper |
| `QDRANT_URL` / `QDRANT_PORT` | `127.0.0.1` / `16333` in the construction helper | Qdrant used during memory construction |
| `BUILD_WORKERS` | `10` | Concurrent memory-construction workers in the helper |
| `NEMORI_LLM_TIMEOUT` | `600` | LLM request timeout during memory construction |
| `MEMORY_CACHE` | `./cache/embeddings` | Query-time item-embedding cache |
| `MEMORY_JUDGE_CACHE` | `./cache/judge` | Cached judge decisions |

---

## Reproducibility Notes

- Use the same original LoCoMo file and conversation order for memory construction, inference, and scoring.
- Reuse the same memory store and embedding model when comparing answering backbones. Asynchronous NEMORI segmentation can make a newly built store differ from the paper's store.
- Keep the judge fixed when comparing answering models by setting `MEMORY_JUDGE_MODEL` or passing `--judge-model`. Model and endpoint choices can affect evaluation outcomes.
- Record model identifiers, dataset version, memory-construction configuration, embedding model, and runtime switches. Each generation run saves its effective `Config` in `config.json`.
- Start with a small `--qids` pilot before a full evaluation. Memory construction and LLM-based scoring also incur API usage.
- Keep datasets, generated stores, outputs, model checkpoints, caches, and credentials outside version control. The cost settings estimate usage; they do not configure provider billing.
- Docker Compose uses project `memory_pipeline` and named database volumes. To reuse volumes created under another project name, configure those existing volumes explicitly before starting the services.

### Third-Party Code

`nemori/` and `tools/build_memory.py` include code from [NEMORI](https://github.com/nemori-ai/nemori), commit `d2a6dff`, under its [MIT license](nemori/LICENSE). Integration changes include shared service configuration, release-relative paths, and the memory-construction timeout adjustment; affected areas are marked `[Integration patch]`.

---

## Citation

If you use QEMem in your research, please cite **QEMem: From Relevant Memories to Sufficient Evidence**. The entry below contains the paper title; author and publication metadata will be added when available.

```bibtex
@misc{qemem,
  title = {QEMem: From Relevant Memories to Sufficient Evidence}
}
```
