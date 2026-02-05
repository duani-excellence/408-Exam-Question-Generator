# 408-Exam-Question-Generator

408 Exam Question Generator (ADK + RAG)

This project uses Google ADK to orchestrate a multi-agent pipeline that generates 408-style questions from a local RAG corpus and produces a per-question audit block.

## Setup

1) Create and activate the virtual environment (already created as `408lab`).
2) Install dependencies:

```powershell
pip install -r requirements.txt
```

3) Add your Gemini API key to `.env` (copy `.env.example`).
4) Put your source materials in `data/raw/`.
5) Build the local index:

```powershell
python scripts/build_index.py
```

## Run (CLI)

Use the ADK CLI to run the agent:

```powershell
adk run adk_agent
```

Then enter a request such as:

```
Generate 1 single-choice DS question for 2024 with medium difficulty.
```

## Output

The agent outputs JSON objects with the following fields:

- `id`
- `year`
- `subject`
- `type`
- `stem`
- `options`
- `answer`
- `explanation`
- `tags`
- `source`
- `audit`

## Notes

- `data/raw/` can include `.txt`, `.md`, `.json`, `.jsonl`, and `.pdf` (requires `pypdf`).
- The default local retrieval uses a lightweight TF-IDF index for simplicity. You can replace it with a vector DB later.
