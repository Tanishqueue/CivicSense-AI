# CivicSense AI

CivicSense AI is an intelligent assistant designed to help users understand **complex civic and legal documents** such as government policies, contracts, and administrative reports.

Users can upload a document (PDF/DOCX/TXT), and CivicSense AI processes the document, generates semantic embeddings locally using **MiniLM**, retrieves relevant context, and answers user questions using **Google Gemini models**.

The system follows a **Retrieval-Augmented Generation (RAG)** pipeline to ensure grounded, explainable responses.

---

## Live Demo

Try the deployed version here:

https://civicsense-ai.onrender.com/

---

# System Architecture / Methodology

The CivicSense AI system follows an **Explainable Retrieval-Augmented Generation (RAG)** architecture consisting of document ingestion, semantic chunking, embedding, retrieval, and grounded answer generation. :contentReference[oaicite:0]{index=0}

![System Architecture](architecture.png)

---

# Results

The CivicSense AI system was evaluated using the **LegalBench-RAG benchmark**, which contains datasets for legal reasoning and document understanding.

### Datasets Used

- **CUAD** – Contract Understanding Atticus Dataset  
- **Privacy-QA** – Privacy policy interpretation dataset  
- **ContractNLI** – Legal entailment classification dataset  
- **MAUD** – Multi-Agreement Understanding Dataset  

---

# Retrieval Performance

| Dataset | Recall@5 | MRR | BERTScore F1 |
|-------|-------|-------|-------|
| CUAD | 100% | 1.000 | 0.7936 |
| Privacy-QA | 100% | 1.000 | 0.8084 |
| ContractNLI | 100% | 1.000 | 0.8010 |
| MAUD | 100% | 1.000 | 0.7936 |
| **Overall Average** | **100%** | **1.000** | **0.7951** |

These results show that the semantic chunking and MiniLM embedding strategy retrieves the correct context segments reliably.

---

# Response Quality

| Dataset | chrF | BLEU | Token F1 | Exact Match | Latency (s) |
|------|------|------|------|------|------|
| CUAD | 4.48 | 0.26 | 2.21% | 0.00% | 0.21 |
| Privacy-QA | 4.41 | 0.38 | 2.30% | 0.00% | 0.26 |
| ContractNLI | 4.94 | 0.64 | 3.27% | 0.00% | 0.21 |
| MAUD | 4.43 | 1.07 | 1.08% | 0.00% | 0.22 |
| **Overall Average** | **4.53** | **0.51** | **2.09%** | **0.00%** | **0.21s** |

Lower lexical overlap scores are expected because the system generates **simplified explanations instead of copying text directly from documents.**

---

# Reliability Evaluation (LLM-as-Judge)

| Metric | Value |
|------|------|
| Average Faithfulness Score | 0.6198 |
| Hallucination Rate | **0.76%** |
| Total Questions Evaluated | 6881 |

The hallucination rate below **1%** indicates strong grounding between generated responses and retrieved document evidence.

---

# Key Takeaways

- Reliable semantic retrieval using MiniLM embeddings
- Evidence-grounded answers using RAG
- Very low hallucination rate (<1%)
- Real-time response latency (~0.21s)
- Explainable responses with supporting context

---

# How It Works

## 1. Uploading a Document

Users upload a document through the interface.

![Upload Interface](image.png)

The system supports:

- PDF
- DOCX
- TXT

The backend extracts text and prepares it for semantic processing.

---

## 2. Document Processing

The uploaded document goes through several steps:

1. **Text Extraction**
   - PDF → PyMuPDF
   - DOCX → python-docx

2. **Normalization**
   - Remove empty lines
   - Clean whitespace

3. **Chunking**
   - Documents are split into ~350 word segments

4. **Embedding Generation**
   - Using the `all-MiniLM-L6-v2` model
   - Each chunk becomes a **384-dimensional embedding vector**

---

## 3. Semantic Retrieval

When the user asks a question:

1. The query is converted into an embedding
2. Cosine similarity is computed with document embeddings
3. Top **5 most relevant chunks** are retrieved

This ensures the model answers **based only on the document content**.

---

## 4. Answer Generation

The retrieved chunks are passed to **Google Gemini Flash Lite**.

The model generates structured responses containing:

- **Answer**
- **Explanation**

If no relevant information exists, the system **abstains instead of hallucinating**.

---

## Asking Questions

After uploading a document, users can ask questions in natural language.

![Question Interface](image-1.png)

The system returns:

- Answer
- Explanation
- Supporting context

This makes the system **explainable and trustworthy**.

---

# Getting Gemini API Keys

This project uses **Google Generative AI (Gemini) API**.

## Step 1 — Create a Google Cloud Project

Go to:

https://console.cloud.google.com/

Then:

1. Select **New Project**
2. Name it `civicsense-ai`
3. Click **Create**

---

## Step 2 — Enable Gemini API

1. Go to **APIs & Services → Library**
2. Search for **Generative Language API**
3. Click **Enable**

---

## Step 3 — Create API Key

1. Go to **APIs & Services → Credentials**
2. Click **Create Credentials → API Key**
3. Copy the generated key

---

## Step 4 — (Recommended) Service Account

1. Go to **IAM & Admin → Service Accounts**
2. Create a service account
3. Assign role **Vertex AI User**
4. Download the JSON credentials file

---

# Setup & Installation

## 1. Clone the repository

```bash
git clone https://github.com/Hari-Sri-T/CivicSense-AI
```

## 2. Navigate into the project

```bash
cd CivicSense-AI
```

---

## 3. Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

---

## 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Download the embedding model

```bash
git clone https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
```

---

## 6. Create `.env` file

Create a `.env` file in the root directory.

Example:

```env
GOOGLE_API_KEY="your_api_key_here"
GOOGLE_PROJECT_ID="your_project_id_here"
GOOGLE_REGION="asia-south1"
GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
```

---

# Running the Application

Start the backend server:

```bash
python3 app.py
```

The backend will run at:

```
http://127.0.0.1:5001
```

Open the **frontend `index.html`** in your browser.

Upload a document and start asking questions.