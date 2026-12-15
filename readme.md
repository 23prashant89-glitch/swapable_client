# Lyra V2 - Swapable Client

A small RAG (Retrieval-Augmented Generation) client that can switch between three
LLM backends without changing any code. It answers Hinglish questions about the
Lyra V2 system using a ChromaDB vector store, a bge-m3 embedding model, and a
translation + RAG + summarization pipeline.

## What it does

1. Translates a Hinglish question into English using a small LLM.
2. Searches a ChromaDB collection with bge-m3 embeddings.
3. Filters chunks below a similarity threshold (0.45) to avoid hallucination.
4. Generates an answer from the retrieved chunks using a big LLM.
5. Summarizes the Q&A into a short Roman Hinglish bullet point.
6. Logs every LLM call with tokens, latency, and estimated cost.

## Project structure

```
77_swapable_client/
├── .env                  # Your real secrets (never commit this)
├── example.env           # Template with placeholder values
├── configs/
│   ├── models.yaml       # Backend profiles and role-to-model mapping
│   └── prompts/          # YAML prompt files (translator, rag_answer, etc.)
├── src/
│   ├── llm_client.py     # OpenAI-compatible client with logging and fallback
│   ├── embedders.py      # OllamaEmbedder wrapper for bge-m3
│   └── prompts.py        # Prompt loading and message building
├── chroma_rag/           # Persistent ChromaDB vector store
├── logs/                 # llm_calls.jsonl token and cost logs
├── workspace.ipynb       # Main notebook: ingest, test, and benchmark
└── requirements.txt      # Python dependencies
```

## Setup

1. Create a virtual environment and install dependencies:

```
python -m venv cenv
cenv\Scripts\activate
pip install -r requirements.txt
```

2. Copy the example environment file and edit it with your own values:

```
copy example.env .env
```

3. Make sure Ollama is running locally with the models you need:

```
ollama pull qwen2.5:3b
ollama pull bge-m3
```

## Environment variables

| Variable      | Purpose                                              |
|---------------|------------------------------------------------------|
| LYRA_PROFILE  | Active backend profile: dev, api, or server          |
| OLLAMA_URL    | Local Ollama OpenAI-compatible endpoint              |
| OLLAMA_KEY    | Ollama API key (usually "ollama")                    |
| API_URL       | Cloud API base URL (e.g. OpenRouter)                 |
| API_KEY       | Cloud API key                                        |
| API_MODEL     | Cloud model name (e.g. qwen/qwen3.5-9b)              |
| VLLM_URL      | vLLM server base URL                                 |
| VLLM_KEY      | vLLM server API key                                  |
| VLLM_MODEL    | vLLM served model name (e.g. qwen-awq)               |

## Backend profiles

The three profiles are defined in `configs/models.yaml`:

- dev: everything runs on local Ollama (qwen2.5:3b).
- api: translation and summarization on local Ollama, RAG answers on a cloud API.
- server: everything runs on a self-hosted vLLM server (qwen-awq).

Switch profiles by setting LYRA_PROFILE in .env or on the command line:

```
set LYRA_PROFILE=dev
set LYRA_PROFILE=api
set LYRA_PROFILE=server
```

## Usage

Open workspace.ipynb in Jupyter and run the cells. The notebook:

1. Loads the LLM client and embedding model.
2. Ingests Hinglish knowledge chunks into ChromaDB.
3. Tests the full pipeline on sample queries.
4. Runs a 10-query benchmark across all three profiles.
5. Exports benchmark_10_queries_full.csv and llm_token_cost_logs.csv.

## Output files

- benchmark_10_queries_full.csv: per-query translation, RAG answer, summary, and step timings.
- llm_token_cost_logs.csv: every LLM call with tokens, latency, and estimated USD cost.
- logs/llm_calls.jsonl: raw JSONL log of all LLM calls.

## Notes

- The similarity threshold of 0.45 discards low-confidence chunks so the LLM
  does not hallucinate answers from unrelated context.
- Roman Hinglish output is enforced with a Devanagari Unicode check; if the
  model replies in Devanagari, the request is retried in roman script.
- The ChromaDB collection is named after the embedding model (knowledge_bge-m3)
  so vectors from different models are never mixed.
