# --- Core Libraries ---
import os
import json
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# --- Document Processing ---
import pymupdf  # Fitz
import docx

# --- Local Embeddings ---
from sentence_transformers import SentenceTransformer

# --- Google AI Integration (for answering only) ---
import google.generativeai as genai
from dotenv import load_dotenv

# --- Setup ---
load_dotenv()

# Configure Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- GOOGLE CLOUD CONFIGURATION ---
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    print("Warning: GOOGLE_API_KEY environment variable not set.")
genai.configure(api_key=API_KEY)

# --- Load Models ---
print("Loading MiniLM local embedding model...")
try:
    EMBED_MODEL = SentenceTransformer("./all-MiniLM-L6-v2")
    print("MiniLM loaded successfully.")
except Exception as e:
    print(f"Fatal Error: Could not load SentenceTransformer model. {e}")
    print("Please ensure 'all-MiniLM-L6-v2' is in the correct directory.")
    exit(1)


# --- In-Memory Storage ---
# document_chunk_store will map an index (int) to a dict:
# { "text": "chunk text...", "metadata": {"file_path": "path/to/file.txt", "page": 1} }
document_chunk_store = {}
# document_embeddings will be a numpy array of vectors
document_embeddings = np.array([])


# --- 1. DOCUMENT PROCESSING ---
def extract_pdf_with_structure(pdf_path: str):
    doc = pymupdf.open(pdf_path)
    results = []
    for pageno in range(doc.page_count):
        page = doc.load_page(pageno)
        text = page.get_text("text")
        if text.strip():
            # Store page number for metadata
            results.append({"text": text, "page": pageno + 1})
    return results


def extract_docx_with_structure(docx_path: str):
    doc = docx.Document(docx_path)
    results = []
    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if text:
            # Store paragraph index for metadata
            results.append({"text": text, "para_idx": i})
    return results

def extract_txt_with_structure(txt_path: str):
    """Extracts text from a plain .txt file, splitting by paragraphs."""
    with open(txt_path, "r", encoding="utf-8") as f:
        content = f.read()
    results = []
    # Split by double newline (common paragraph separator)
    for i, para in enumerate(content.split('\n\n')):
        text = para.strip()
        if text:
            results.append({"text": text, "para_idx": i})
    return results


def semantic_chunker(structured_parts: list[dict], file_path: str, max_tokens=350, overlap_tokens=50):
    """
    Simple semantic chunker: splits long documents into manageable chunks.
    
    MODIFIED: Now accepts 'file_path' and passes metadata into the chunk.
    """
    chunks = []
    buffer = ""
    buffer_metadata = {"file_path": file_path} # Base metadata
    
    for part in structured_parts:
        text = part["text"].strip()
        if not text:
            continue

        # Get metadata from the current part (e.g., page number)
        current_metadata = {"file_path": file_path}
        if "page" in part:
            current_metadata["page"] = part["page"]
        if "para_idx" in part:
            current_metadata["para_idx"] = part["para_idx"]

        if len(buffer.split()) + len(text.split()) > max_tokens:
            if buffer:
                # Append the old buffer with its collected metadata
                chunks.append({"text": buffer, "metadata": buffer_metadata})
            # Start new buffer
            buffer = text
            buffer_metadata = current_metadata # New buffer gets metadata of current part
        else:
            # Add to buffer
            buffer += " " + text
            # Update buffer metadata to reflect the *latest* part added
            buffer_metadata = current_metadata 
            
    if buffer:
        # Append the final buffer
        chunks.append({"text": buffer, "metadata": buffer_metadata})
        
    return chunks


# --- 2. AI & RAG CORE LOGIC ---
def embed_texts_local(texts: list[str]) -> list:
    """
    Use local MiniLM embeddings.
    """
    try:
        return EMBED_MODEL.encode(texts, convert_to_numpy=True).tolist()
    except Exception as e:
        print(f"Error in local embedding: {e}")
        return []


def store_in_memory(chunk_embeddings: list, chunks: list[dict]):
    """
    MODIFIED: Clears and resets the store.
    Stores chunk text AND metadata.
    """
    global document_chunk_store, document_embeddings
    
    # Clear existing store
    document_chunk_store = {}
    document_embeddings = []

    if not chunk_embeddings or not chunks:
        print("Warning: store_in_memory called with empty chunks or embeddings.")
        return False

    document_embeddings = np.array(chunk_embeddings)
    for i, chunk in enumerate(chunks):
        # Store the full chunk dict (text + metadata)
        document_chunk_store[i] = {
            'text': chunk['text'],
            'metadata': chunk.get('metadata', {})
        }

    print(f"Successfully stored {len(document_chunk_store)} chunks in memory.")
    return True


def retrieve_from_memory(query_embedding: list[float]) -> list[tuple[dict, float]]:
    """
    MODIFIED: Returns the full chunk object (text + metadata) and score.
    """
    global document_chunk_store, document_embeddings
    
    if not document_chunk_store or document_embeddings.size == 0:
        return []

    query_vec = np.array(query_embedding).reshape(1, -1)
    similarities = cosine_similarity(query_vec, document_embeddings)[0]
    
    # Get top 5 indices
    top_k = min(5, len(document_chunk_store))
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    results = []
    for i in top_indices:
        # Append the full stored object (dict) and its score
        results.append((document_chunk_store[i], similarities[i]))

    return results


def generate_answer_prompt(query: str, top_chunks: list) -> str:
    """
    Unchanged: Expects a list of (text, score) tuples.
    """
    sources_text = "\n\n".join([f"[Source {i+1}]:\n{txt}" for i, (txt, _) in enumerate(top_chunks)])
    prompt = f"""You are a helpful assistant. Use ONLY the provided sources to answer the user's QUERY. Respond in a valid JSON format with the keys: "answer" and "explanation".
- The "answer" key must contain a direct answer.
- The "explanation" key should briefly describe how you arrived at the answer.
If the sources are NOT relevant, the "answer" key must be "The provided documents do not contain specific information on this topic."

SOURCES:
---
{sources_text}
---
QUERY: {query}
"""
    return prompt


def llm_call_fn(prompt: str) -> dict:
    try:
        model = genai.GenerativeModel('gemini-flash-lite-latest')

        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                response_mime_type="application/json"
            )
        )
    
        return json.loads(response.text)
    except Exception as e:
        print(f"Gemini API call failed: {e}")
        # Try to parse error if it's a JSON response
        try:
            error_json = json.loads(response.text)
            return {"answer": "Error: API call failed.", "explanation": error_json.get("error", {}).get("message", str(e))}
        except Exception:
             return {"answer": "Error: Could not generate a response.", "explanation": str(e)}


# --- 3. FLASK API ENDPOINTS ---
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    MODIFIED: Supports .txt and passes file_path to semantic_chunker.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        print("1. Extracting text...")
        file_ext = os.path.splitext(filename)[1].lower()
        if file_ext == ".pdf":
            structured_text = extract_pdf_with_structure(filepath)
        elif file_ext == ".docx":
            structured_text = extract_docx_with_structure(filepath)
        elif file_ext == ".txt":
            structured_text = extract_txt_with_structure(filepath)
        else:
            return jsonify({'error': 'Unsupported file type. Please use .pdf, .docx, or .txt'}), 400

        print("2. Chunking document...")
        # Pass the filepath to be stored as metadata
        chunks = semantic_chunker(structured_text, file_path=filepath)
        chunk_texts = [c['text'].strip() for c in chunks if c['text'].strip()]

        if not chunk_texts:
            return jsonify({'error': 'No valid text found in document.'}), 400

        print("3. Embedding text chunks locally with MiniLM...")
        chunk_embeddings = embed_texts_local(chunk_texts)
        if not chunk_embeddings:
            return jsonify({'error': 'Failed to embed chunks.'}), 500

        print(f"4. Storing {len(chunk_embeddings)} chunks in memory...")
        # store_in_memory clears the store first, then adds new chunks
        store_in_memory(chunk_embeddings, chunks)

        return jsonify({'message': 'File processed successfully.'}), 200
    return jsonify({'error': 'File processing failed'}), 500


@app.route('/query', methods=['POST'])
def ask_question():
    """
    MODIFIED: Now returns 'sources' in the final JSON response.
    """
    data = request.get_json()
    query = data.get('query')
    if not query:
        return jsonify({'error': 'No query provided'}), 400

    print("1. Embedding query locally with MiniLM...")
    query_embeddings = embed_texts_local([query])
    if not query_embeddings:
        return jsonify({"error": "Failed to get embedding for the query."}), 500

    query_embedding = query_embeddings[0]

    print("2. Retrieving chunks from memory...")
    # retrieved_chunks is a list of: ( {text: "...", metadata: {...}}, score )
    retrieved_chunks_with_scores = retrieve_from_memory(query_embedding)

    # --- NEW: Extract sources for evaluation ---
    retrieved_sources = []
    for chunk_obj, score in retrieved_chunks_with_scores:
        file_path = chunk_obj.get("metadata", {}).get("file_path", "unknown_source")
        retrieved_sources.append(file_path)
    # ------------------------------------------

    # Prepare chunks for the prompt (it expects list of (text, score) tuples)
    top_chunks_for_prompt = [(chunk_obj["text"], score) for chunk_obj, score in retrieved_chunks_with_scores]

    print("3. Generating prompt...")
    prompt = generate_answer_prompt(query, top_chunks_for_prompt)

    print("4. Calling Gemini LLM...")
    result = llm_call_fn(prompt) # result is {"answer": "...", "explanation": "..."}

    # --- NEW: Add sources to the final response ---
    result["sources"] = retrieved_sources
    # --------------------------------------------

    return jsonify(result), 200

# --- 4. NEW ENDPOINTS FOR EVALUATION ---

@app.route('/clear_index', methods=['POST'])
def clear_index():
    """
    NEW: Endpoint to clear the in-memory vector store.
    """
    global document_chunk_store, document_embeddings
    try:
        document_chunk_store = {}
        document_embeddings = np.array([])
        print("Successfully cleared in-memory store.")
        return jsonify({"status": "success", "message": "Index cleared."})
    except Exception as e:
        print(f"Error clearing index: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/load_file', methods=['POST'])
def load_file():
    """
    NEW: Endpoint to load a single file from a provided path.
    This is used by the evaluation script.
    """
    data = request.json
    filepath = data.get('file_path')
    
    if not filepath or not os.path.exists(filepath):
        return jsonify({"status": "error", "message": f"File not found or path not provided: {filepath}"}), 400
        
    try:
        print(f"1. Loading file: {filepath}")
        file_ext = os.path.splitext(filepath)[1].lower()
        
        # Determine file type and extract text
        if file_ext == ".pdf":
            structured_text = extract_pdf_with_structure(filepath)
        elif file_ext == ".docx":
            structured_text = extract_docx_with_structure(filepath)
        elif file_ext == ".txt":
            structured_text = extract_txt_with_structure(filepath)
        else:
            # Fallback for other text-based formats (like .md, etc.)
            print(f"Warning: Unhandled file type {file_ext}, reading as plain text.")
            structured_text = extract_txt_with_structure(filepath)

        if not structured_text:
            print(f"Warning: No text extracted from {filepath}")
            structured_text = []

        print("2. Chunking document...")
        # Pass the filepath to be stored as metadata
        chunks = semantic_chunker(structured_text, file_path=filepath)
        chunk_texts = [c['text'].strip() for c in chunks if c['text'].strip()]

        if not chunk_texts:
            print(f"Warning: No valid text chunks created from {filepath}.")
            # We still clear the index as per store_in_memory's behavior
            store_in_memory([], []) 
            return jsonify({"status": "success", "message": f"File processed, but no text chunks created: {filepath}"})

        print("3. Embedding text chunks locally with MiniLM...")
        chunk_embeddings = embed_texts_local(chunk_texts)
        if not chunk_embeddings:
            return jsonify({'error': f'Failed to embed chunks for {filepath}.'}), 500

        print(f"4. Storing {len(chunk_embeddings)} chunks in memory...")
        # store_in_memory CLEARS the index first, then adds these chunks.
        # This is the desired behavior for the eval script.
        store_in_memory(chunk_embeddings, chunks)

        return jsonify({"status": "success", "message": f"Loaded {len(chunks)} chunks from {filepath}."})
    except Exception as e:
        print(f"Error in /load_file: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == '__main__':
    # Note: debug=True reloads the app, which is fine, but any in-memory
    # store will be wiped on code changes.
    app.run(debug=True, port=5001)

# --- End of File ---