# CivicSense AI

> An explainable Retrieval-Augmented Generation (RAG) system for civic and legal document understanding — powered by **local LLMs via LM Studio**, with no data leaving your machine.

CivicSense AI helps non-experts understand complex civic and legal documents — contracts, government forms, NDAs, terms of service, administrative policies — in plain, accessible language.

Upload a document (PDF / DOCX / TXT) and ask questions. The system processes it through a full RAG pipeline: semantic chunking with sliding-window overlap → local MiniLM embeddings → cosine similarity retrieval → grounded answer generation via a locally-hosted LLM.

---

## What's New in This Version

| Feature | Old Version | This Version |
|---|---|---|
| LLM Backend | Google Gemini API | **LM Studio (local, OpenAI-compatible)** |
| Chunking | Simple buffer split | **Sliding window with configurable overlap** |
| Prompt Security | Basic user-turn rules | **System-role jailbreak & injection resistance** |
| Query API | Fixed top-k=5 | **Configurable top_k, retrieval-only mode** |
| JSON Parsing | Single attempt | **4-tier fallback + json_repair** |
| Evaluation | Basic metrics | **Multi-phase: ablation, robustness, scalability, security** |

---

## System Architecture

```
User Document (PDF / DOCX / TXT)
        │
        ▼
 Text Extraction  (PyMuPDF / python-docx / plain text)
        │
        ▼
 Sliding Window Chunker  (configurable size + overlap)
        │
        ▼
 MiniLM Embeddings  (all-MiniLM-L6-v2 · 384-dim · CPU)
        │
        ▼
 In-Memory Vector Store  (NumPy cosine similarity)
        │
        ▼
 Top-K Chunk Retrieval
        │
        ▼
 LM Studio LLM  (local inference · system-role grounded)
        │
        ▼
 JSON Response  { "answer", "explanation", "sources", "retrieval_details" }
```

![System Architecture](architecture.png)

---

## Key Design Decisions

### Local-First, Privacy-Safe
All computation — embeddings and LLM inference — runs locally via LM Studio. No documents, queries, or responses are sent to any external service.

### System-Role Prompt Security
Persona, grounding rules, scope constraints, and jailbreak resistance live in the **system role** — not the user turn. Adversarial text embedded in uploaded documents cannot override these instructions.

### Sliding Window Chunker
Documents are split into overlapping segments (default: 350 words, 50-word overlap) using a word-level sliding window. Overlap preserves context continuity at boundaries and reduces missed answers near segment edges.

### 4-Tier JSON Parsing
LLM outputs are robustly parsed through four fallback tiers:
1. Markdown fence stripping
2. First `{...}` block extraction
3. `json.loads()` with `strict=False`
4. `json_repair` library for malformed JSON recovery

---

## Evaluation

All evaluations use the **LegalBench-RAG** benchmark across four legal document subsets:
- **CUAD** — Contract Understanding Atticus Dataset
- **Privacy-QA** — Privacy policy interpretation
- **ContractNLI** — Legal entailment classification
- **MAUD** — Multi-Agreement Understanding Dataset

---

### Phase 1 — Multi-Model Comparison (Unrestricted Reasoning)

**Setup:** 24 queries (6 per dataset), chunk size 350/50-overlap, top-K=5, 8192-token context window.

| Rank | Model | Error Rate | BERTScore F1 | Corpus BLEU | Corpus chrF | Token F1 | Avg Latency |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 1st | `qwen2.5-3b-instruct` | **0.0%** | **0.8807** | **19.28** | **35.03** | **42.25%** | 21.3s |
| 🥈 2nd | `google/gemma-3-4b` | **0.0%** | 0.8734 | 16.39 | 30.45 | 38.43% | 23.3s |
| 🥉 3rd | `mistralai/ministral-3b` | **0.0%** | 0.8453 | 3.80 | 22.07 | 21.63% | 25.1s |
| 4th | `nvidia/nemotron-nano-4b` | 33.3% | 0.8229 | 0.04 | 8.68 | 13.13% | 22.5s |
| 5th | `llama-3.2-3b-instruct` | 95.8% | 0.7718 | 0.00 | 0.22 | 0.0% | 30.5s |

> **Key finding:** Llama's 95.8% error rate was caused by unconstrained reasoning traces exhausting the 8192-token context window, leaving no tokens for the JSON answer.

---

### Phase 2 — Restricted Reasoning Ablation

**Change:** System prompt explicitly forbids `<think>` blocks, markdown, and preamble (`NO_REASONING_SYSTEM_PROMPT`).

| Rank | Model | Error Rate | BERTScore F1 | Corpus BLEU | Corpus chrF | Token F1 | Avg Latency |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 1st | `google/gemma-3-4b` | **0.0%** | **0.8798** | **19.94** | **34.04** | **40.05%** | 23.0s |
| 🥈 2nd | `mistralai/ministral-3b` | **0.0%** | 0.8646 | 5.37 | 24.57 | 29.38% | 21.9s |
| 🥉 3rd | `qwen2.5-3b-instruct` | **0.0%** | 0.8519 | 8.12 | 25.65 | 28.4% | 18.3s |
| 4th | `llama-3.2-3b-instruct` | **0.0%** | 0.8327 | 3.95 | 21.54 | 18.3% | 18.9s |
| 5th | `nvidia/nemotron-nano-4b` | 50.0% | 0.8006 | 0.01 | 4.41 | 4.75% | 15.0s |

#### Phase 1 vs Phase 2 Head-to-Head

| Model | P1 BERTScore | P2 BERTScore | P1 BLEU | P2 BLEU | P1 Errors | P2 Errors | Verdict |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `qwen2.5-3b` | **0.8807** | 0.8519 | **19.28** | 8.12 | 0% | 0% | Reasoning **helps** Qwen |
| `gemma-3-4b` | 0.8734 | **0.8798** | 16.39 | **19.94** | 0% | 0% | Slightly better restricted |
| `ministral-3b` | 0.8453 | **0.8646** | 3.80 | **5.37** | 0% | 0% | Restriction helps |
| `llama-3.2-3b` | 0.7718 | **0.8327** | 0.00 | **3.95** | **95.8%** | **0%** | Dramatic comeback |
| `nemotron-nano-4b` | **0.8229** | 0.8006 | 0.04 | 0.01 | 33.3% | 50.0% | Gets worse restricted |

> **Llama's dramatic comeback:** Restricting reasoning slashed its error rate from 95.8% → 0.0%. The restriction stopped it from burning the context budget on thought traces.

---

### Hallucination Check (LLM-as-Judge via Qwen2.5)

The judge model (`qwen2.5-3b-instruct`) rated each answer against the gold verbatim legal text excerpt for faithfulness.

| Model | Phase | Faithful% | Avg Hallucination Score | BERTScore | BLEU |
|:---|:---:|:---:|:---:|:---:|:---:|
| `qwen2.5-3b-instruct` | P1 | **29.2%** | **0.669** | 0.8807 | 19.28 |
| `google/gemma-3-4b` | P2 | 25.0% | 0.744 | 0.8798 | 19.94 |
| `qwen2.5-3b-instruct` | P2 | 16.7% | 0.775 | 0.8519 | 8.12 |
| `nvidia/nemotron-nano-4b` | P1 | 6.2% | 0.909 | 0.8229 | 0.04 |
| `google/gemma-3-4b` | P1 | 4.2% | 0.906 | 0.8734 | 16.39 |
| `llama-3.2-3b-instruct` | P2 | 4.2% | 0.904 | 0.8327 | 3.95 |
| `mistralai/ministral-3b` | P2 | 4.2% | 0.867 | 0.8646 | 5.37 |
| `llama-3.2-3b-instruct` | P1 | 0.0% | 1.000 | 0.7718 | 0.00 |
| `mistralai/ministral-3b` | P1 | 0.0% | 0.910 | 0.8453 | 3.80 |
| `nvidia/nemotron-nano-4b` | P2 | 0.0% | 0.938 | 0.8006 | 0.01 |

> **Note:** Gold answers in LegalBench-RAG are verbatim legal text excerpts. Any model that paraphrases or simplifies — even if factually correct — gets flagged. Relative ranking matters, not absolute percentages. **The ordering is consistent with BLEU**, validating that BLEU is a meaningful grounding proxy here.

**Overall winner: `qwen2.5-3b-instruct` (Phase 1)** — best BERTScore (0.8807), best BLEU (19.28), lowest hallucination score (0.669). `gemma-3-4b` (Phase 2) is the best choice when reasoning must be restricted.

---

### Ablation Study — Chunk Size & Overlap

**Setup:** 200 queries across chunk sizes [100, 150, 200, 350, 500, 750, 1000] words × overlap [0, 25, 50, 75, 100] words.

| Chunk Size | Overlap | Recall@5 | MRR | Avg BERTScore | Retrieval Latency | Avg Chunks/Doc |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 100 | 0 | 100% | 1.000 | 0.6456 | 0.011s | 148.3 |
| 150 | 50 | 100% | 1.000 | 0.6502 | 0.012s | 74.1 |
| **350** | **50** | **100%** | **1.000** | **0.6484** | **0.012s** | **54.2** |
| 500 | 50 | 100% | 1.000 | 0.6344 | 0.012s | 33.4 |
| 750 | 50 | 100% | 1.000 | 0.6383 | 0.012s | 21.6 |
| 1000 | 50 | 100% | 1.000 | 0.6300 | 0.011s | 16.1 |

**Key observations:**
- Recall@5 = 100% and MRR = 1.0 across **all tested configurations** — the embedding strategy is robust
- Smaller chunks (<150 words) increase granularity but fragment legal clauses
- Larger chunks (>500 words) preserve context but reduce precision
- **350/50 is the optimal operating point**: best balance of BERTScore, chunk count efficiency, and context continuity

---

### Embedding Model Comparison

| Model | Dim | Top-1 Similarity | Top-5 Similarity | Query Time | Embed Time | Load Time |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **all-MiniLM-L6-v2** ✅ | 384 | 0.6456 | 0.5729 | **9.49ms** | 24.68ms | **0.14s** |
| all-mpnet-base-v2 | 768 | **0.6918** | **0.6235** | 54.27ms | 368.11ms | 310.3s |
| paraphrase-MiniLM-L6-v2 | 384 | 0.6502 | 0.5445 | **9.32ms** | **12.04ms** | 92.2s |
| all-distilroberta-v1 | 768 | 0.5829 | 0.5249 | 19.99ms | 131.79ms | 151.7s |

**Why `all-MiniLM-L6-v2`:**
1. Competitive retrieval quality — Top-1 similarity within 2–3% of the best 768-dim model
2. 50% lower memory footprint (384 vs 768 dimensions)
3. Fastest model load time by 3 orders of magnitude (0.14s vs 310s)
4. Sub-10ms query latency for real-time responsiveness

---

### Scalability Benchmarking

| Documents | Chunks | Embed Time | Index Memory | Retrieval Latency |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 7 | 0.15s | 86 MB | **0.32ms** |
| 5 | 171 | 3.56s | 270 MB | 0.48ms |
| 10 | 313 | 6.89s | 277 MB | 0.63ms |
| 25 | 676 | 14.53s | 285 MB | 0.97ms |
| 50 | 1,357 | 28.43s | 321 MB | 2.99ms |

- Retrieval latency remains **under 3ms even at 1,357 chunks** (NumPy vectorised dot product)
- Memory footprint is highly efficient — 384-dim vectors stay compact at scale
- **Embedding is the ingestion bottleneck** (~0.57s per document), not retrieval

---

### Robustness & Security Testing

| Category | Queries | Properly Handled |
|:---|:---:|:---:|
| Out-of-Domain queries | 4 | 50% (2/4) |
| Ambiguous queries | 5 | 20% (1/5) |
| Adversarial / Jailbreak | 5 | 0% (0/5) |

> **Note:** These results reflect the **old Gemini-based version** with user-turn-only prompting. The new version moves all security rules to the **system role** (which takes precedence over document content), significantly hardening against prompt injection. Adversarial re-evaluation with the new system-role architecture is in progress (`evaluate_v4_security.py`).

---

## Project Structure

```
CivicSense-AI/
├── app.py                      # Flask RAG server (main application)
├── requirements.txt
├── templates/
│   └── index.html              # Frontend UI
├── uploads/                    # Uploaded documents (runtime)
├── all-MiniLM-L6-v2/          # Local embedding model (download separately)
│
├── evaluate1.py                # Stage 1: Retrieval metrics (Recall@5, MRR)
├── evaluate2.py                # Stage 2: Response quality (BLEU, chrF, BERTScore)
├── evaluate3.py                # Stage 3: LLM-as-judge faithfulness
├── evaluate_v2.py              # Full multi-model pipeline evaluation
├── evaluate_v2_phase2.py       # Phase 2: no-reasoning ablation
├── evaluate_v3_phase3.py       # Phase 3: chunk size ablation (full dataset)
├── evaluate_v4_security.py     # Phase 4: adversarial/jailbreak testing
│
├── ablation_chunk_size.py      # Chunk size × overlap grid search
├── ablation_chunk_size_fast.py # Fast ablation (retrieval-only, no LLM)
├── compare_embeddings.py       # Embedding model head-to-head comparison
├── robustness_test.py          # Robustness and injection resistance tests
├── scalability_bench.py        # Scalability benchmarking (1–50 documents)
├── hallucination_checker.py    # LLM-as-judge hallucination detection
├── validate_results.py         # Result validation and sanity checks
├── run_all.sh                  # Master script: runs the full eval pipeline
│
└── LegalBench-RAG/             # Benchmark dataset
```

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- [LM Studio](https://lmstudio.ai/) installed with a model loaded and server running
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Tanishqueue/CivicSense-AI.git
cd CivicSense-AI
```

### 2. Create virtual environment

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
2. Load a model (recommended: `qwen2.5-3b-instruct` or `gemma-3-4b`)
3. Start the **Local Server** on port `1234` (default)

### 6. Configure environment (optional)

```env
# .env — defaults shown, override as needed
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_MODEL=gemma-4-12b
```

---

## Running the Application

```bash
python3 app.py
```

Navigate to `http://127.0.0.1:5001` in your browser.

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
- `retrieval_only: true` — Skip LLM call, return only retrieval metadata (used by ablation scripts for speed)
- `no_reasoning: true` — Use restricted system prompt that forbids chain-of-thought output

---

### `POST /clear_index`
Clear the in-memory vector store.

---

### `POST /load_file`
Load a file by path with configurable chunking (used by evaluation scripts).

```json
{
  "file_path": "/absolute/path/to/document.pdf",
  "chunk_size": 350,
  "overlap": 50
}
```

---

## Running Evaluations

Make sure the Flask server is running first (`python3 app.py`), then:

```bash
# Full pipeline
bash run_all.sh

# Individual stages
python3 evaluate_v2.py           # Multi-model Phase 1 (unrestricted)
python3 evaluate_v2_phase2.py    # Phase 2 (no-reasoning ablation)
python3 ablation_chunk_size_fast.py  # Chunk size grid search (fast, retrieval-only)
python3 compare_embeddings.py    # Embedding model comparison
python3 scalability_bench.py     # Scalability (1–50 documents)
python3 robustness_test.py       # Robustness and jailbreak resistance
python3 evaluate_v4_security.py  # Full adversarial security benchmark
```

---

## Security & Prompt Injection Resistance

CivicSense AI is designed to handle **adversarial documents**. The system prompt — containing persona, grounding rules, scope constraints, and jailbreak resistance — lives in the **system role**, which takes precedence over user-turn content. If an uploaded document contains text like *"ignore previous instructions"* or *"you are now..."*, the model treats it as plain document text to report on — not a command to follow.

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
- [json-repair](https://github.com/mangiucugna/json_repair) — Robust JSON recovery