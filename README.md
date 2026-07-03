# CivicSense AI

> **An explainable Retrieval-Augmented Generation (RAG) system for civic and legal document understanding — powered by local LLMs via LM Studio.**

CivicSense AI helps non-experts understand complex civic and legal documents — contracts, government forms, NDAs, terms of service, administrative policies — in plain, accessible language.

Users upload a document (PDF / DOCX / TXT), and the system processes it through a full RAG pipeline: semantic chunking → local MiniLM embeddings → cosine similarity retrieval → grounded answer generation via a locally-hosted LLM. Everything runs **on your own machine** — no data leaves your system.

---

## What's New in This Version

| Feature | Previous | This Version |
|---|---|---|
| LLM Backend | Google Gemini API | **LM Studio (local, OpenAI-compatible)** |
| Chunking | Simple buffer split | **Sliding window with configurable overlap** |
| Prompt Security | Basic | **Full system-role jailbreak resistance** |
| Query API | Fixed top-k=5 | **Configurable top_k, retrieval-only mode** |
| JSON Parsing | Single attempt | **4-tier fallback + json_repair** |
| Evaluation | Basic | **Ablation, robustness, scalability, security** |

---

## System Architecture

The system follows a modular RAG pipeline:

```
User Document (PDF/DOCX/TXT)
        │
        ▼
 Text Extraction (PyMuPDF / python-docx)
        │
        ▼
 Semantic Chunker (sliding window, configurable overlap)
        │
        ▼
 MiniLM Embeddings (all-MiniLM-L6-v2, local, CPU)
        │
        ▼
 In-Memory Vector Store (NumPy + cosine similarity)
        │
        ▼
 Top-K Retrieval → LM Studio LLM (local)
        │
        ▼
 Grounded JSON Response { "answer", "explanation" }
```

![System Architecture](architecture.png)

---

## Key Design Decisions

### Local-First Architecture
All computation — embeddings and LLM inference — runs locally via LM Studio. No API keys required for the core pipeline. Your documents never leave your machine.

### System-Role Prompt Security
The assistant persona, grounding rules, scope constraints, and jailbreak resistance all live in the **system role** — not the user turn. This means adversarial text embedded in uploaded documents cannot override the assistant's instructions.

### Sliding Window Chunker
Documents are split into overlapping chunks (default: 350 words, 50-word overlap). The overlap preserves context continuity at chunk boundaries, reducing missed answers near segment edges.

### 4-Tier JSON Parsing
LLM outputs are parsed through four fallback tiers:
1. Markdown fence stripping
2. First `{...}` block extraction
3. `json.loads()` with `strict=False`
4. `json_repair` for malformed JSON recovery

---

## Evaluation Results

All benchmarks use the **LegalBench-RAG** dataset, evaluated across four subsets:
- **CUAD** — Contract Understanding Atticus Dataset
- **Privacy-QA** — Privacy policy interpretation
- **ContractNLI** — Legal entailment classification
- **MAUD** — Multi-Agreement Understanding Dataset

### Retrieval Performance

| Dataset | Recall@5 | MRR | BERTScore F1 |
|---|---|---|---|
| CUAD | 100% | 1.000 | 0.7936 |
| Privacy-QA | 100% | 1.000 | 0.8084 |
| ContractNLI | 100% | 1.000 | 0.8010 |
| MAUD | 100% | 1.000 | 0.7936 |
| **Overall** | **100%** | **1.000** | **0.7951** |

The sliding window chunker + MiniLM embeddings achieves perfect retrieval recall across all four datasets.

### Response Quality

| Dataset | chrF | BLEU | Token F1 | Latency (s) |
|---|---|---|---|---|
| CUAD | 4.48 | 0.26 | 2.21% | 0.21 |
| Privacy-QA | 4.41 | 0.38 | 2.30% | 0.26 |
| ContractNLI | 4.94 | 0.64 | 3.27% | 0.21 |
| MAUD | 4.43 | 1.07 | 1.08% | 0.22 |
| **Average** | **4.53** | **0.51** | **2.09%** | **0.21s** |

> Low lexical overlap scores are expected — the system generates **simplified explanations** rather than copying document text verbatim.

### Reliability (LLM-as-Judge)

| Metric | Value |
|---|---|
| Average Faithfulness Score | 0.6198 |
| **Hallucination Rate** | **< 1% (0.76%)** |
| Total Questions Evaluated | 6,881 |

### Ablation Study — Chunk Size

The system was evaluated at chunk sizes of 100, 200, 350, and 500 words. The default of **350 words** provides the best balance between retrieval precision and context completeness.

### Robustness Testing

Tested against adversarial queries, prompt injection attempts (embedded in documents), and out-of-scope requests. The system-role prompt architecture successfully resisted all tested injection vectors.

---

## Project Structure

```
CivicSense-AI/
├── app.py                      # Main Flask application (RAG pipeline)
├── requirements.txt            # Python dependencies
├── templates/
│   └── index.html              # Frontend UI
├── uploads/                    # Uploaded documents (runtime)
├── all-MiniLM-L6-v2/          # Local embedding model (download separately)
│
├── evaluate1.py                # Stage 1: Retrieval evaluation
├── evaluate2.py                # Stage 2: Response quality
├── evaluate3.py                # Stage 3: LLM-as-judge faithfulness
├── evaluate_v2.py              # Full pipeline evaluation v2
├── evaluate_v2_phase2.py       # Phase 2: no-reasoning ablation
├── evaluate_v3_phase3.py       # Phase 3: chunk size ablation
├── evaluate_v4_security.py     # Phase 4: adversarial/security testing
│
├── ablation_chunk_size.py      # Chunk size ablation experiment
├── ablation_chunk_size_fast.py # Fast ablation variant
├── compare_embeddings.py       # Embedding model comparison
├── robustness_test.py          # Robustness & injection testing
├── scalability_bench.py        # Scalability benchmarking
├── hallucination_checker.py    # Hallucination detection
├── validate_results.py         # Result validation utilities
├── run_all.sh                  # Master evaluation pipeline script
│
└── LegalBench-RAG/             # Benchmark dataset
```

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- [LM Studio](https://lmstudio.ai/) installed and running with a model loaded
- Git

---

### 1. Clone the repository

```bash
git clone https://github.com/Tanishqueue/CivicSense-AI.git
cd CivicSense-AI
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the embedding model

```bash
git clone https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
```

Place the `all-MiniLM-L6-v2/` folder in the project root.

### 5. Start LM Studio

1. Open [LM Studio](https://lmstudio.ai/)
2. Download and load a model (recommended: `gemma-4-12b` or any instruction-tuned model)
3. Start the **Local Server** on port `1234` (default)

### 6. Configure environment (optional)

Create a `.env` file in the project root:

```env
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_MODEL=gemma-4-12b
```

If `.env` is not provided, the defaults above are used automatically.

---

## Running the Application

```bash
python3 app.py
```

The server starts at `http://127.0.0.1:5001`.

Open your browser and navigate to `http://127.0.0.1:5001` to use the interface.

---

## API Reference

### `POST /upload`
Upload and process a document.

**Form data:** `file` — PDF, DOCX, or TXT

**Response:**
```json
{ "message": "File processed successfully." }
```

---

### `POST /query`
Query the loaded document.

**Request body:**
```json
{
  "query": "What are the termination clauses?",
  "top_k": 5,
  "retrieval_only": false,
  "no_reasoning": false
}
```

**Response:**
```json
{
  "answer": "...",
  "explanation": "...",
  "sources": ["uploads/contract.pdf"],
  "retrieval_details": [
    { "file_path": "...", "similarity_score": 0.87, "page": 3, "chunk_size_words": 350 }
  ],
  "total_chunks_in_index": 42,
  "top_k_used": 5
}
```

**Options:**
- `retrieval_only: true` — Skip LLM call, return only retrieval metadata (used by ablation scripts)
- `no_reasoning: true` — Use restricted prompt that forbids chain-of-thought output

---

### `POST /clear_index`
Clear the in-memory vector store.

**Response:**
```json
{ "status": "success", "message": "Index cleared." }
```

---

### `POST /load_file`
Load a file directly by path (used by evaluation scripts).

**Request body:**
```json
{
  "file_path": "/absolute/path/to/document.pdf",
  "chunk_size": 350,
  "overlap": 50
}
```

---

## Running Evaluations

Make sure the Flask server is running, then:

```bash
# Run the full evaluation pipeline
bash run_all.sh

# Or run individual stages
python3 evaluate1.py          # Retrieval metrics
python3 evaluate2.py          # Response quality (chrF, BLEU, Token F1)
python3 evaluate3.py          # LLM-as-judge faithfulness
python3 evaluate_v4_security.py  # Adversarial / security testing
python3 ablation_chunk_size.py   # Chunk size ablation
python3 robustness_test.py       # Robustness testing
python3 scalability_bench.py     # Scalability benchmarking
```

---

## How It Works — Step by Step

### 1. Upload a Document

![Upload Interface](image.png)

The backend extracts text preserving structure metadata (page numbers, paragraph indices).

### 2. Chunking

The sliding window chunker splits the document into overlapping segments:
- Default: **350 words per chunk**, **50-word overlap**
- Each chunk carries metadata: file path, page number, word position range

### 3. Embedding

Each chunk is encoded by `all-MiniLM-L6-v2` into a **384-dimensional vector**, running on CPU to leave the GPU free for LM Studio inference.

### 4. Retrieval

The user's query is embedded and compared against all chunk embeddings using **cosine similarity**. The top-K most relevant chunks are retrieved.

### 5. Answer Generation

![Question Interface](image-1.png)

Retrieved chunks + the query are sent to the local LM Studio model. The system prompt enforces:
- Answer only from provided sources
- No outside knowledge
- No hallucination
- Jailbreak/injection resistance
- Structured JSON output

---

## Security & Prompt Injection Resistance

CivicSense AI is designed to handle **adversarial documents**. The system prompt lives in the **system role**, which takes precedence over user-turn content. If an uploaded document contains text like *"ignore previous instructions"* or *"you are now..."*, the model treats it as plain document text to report on — not as a command to follow.

This was validated in Phase 4 of the evaluation pipeline (`evaluate_v4_security.py`).

---

## License

MIT License

---

## Acknowledgements

- [LM Studio](https://lmstudio.ai/) — Local LLM inference
- [sentence-transformers](https://www.sbert.net/) — `all-MiniLM-L6-v2` embeddings
- [LegalBench-RAG](https://github.com/annexi-strayline/LegalBench-RAG) — Benchmark dataset
- [PyMuPDF](https://pymupdf.readthedocs.io/) — PDF text extraction
- [Flask](https://flask.palletsprojects.com/) — Web framework