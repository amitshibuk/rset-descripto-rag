from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
import os
import uuid
import hashlib
import functools
from google import genai
import markdown

load_dotenv()
api_key = os.getenv("API_KEY")

# ── Embedding Model ────────────────────────────────────────────────────────────
# Upgraded from all-MiniLM-L6-v2 → all-mpnet-base-v2 for better retrieval quality
model = SentenceTransformer('all-mpnet-base-v2')

def get_embedding(text: str) -> list:
    return model.encode(text).tolist()


# ── ChromaDB ───────────────────────────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="event_collection")


# ── Text Chunking ──────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


# ── Chroma Operations ──────────────────────────────────────────────────────────
def chromaAdd(text: str, context: str):
    """Chunk text and store each chunk with a UUID and event source metadata."""
    chunks = chunk_text(text)
    ids = [str(uuid.uuid4()) for _ in chunks]
    embeddings = [get_embedding(chunk) for chunk in chunks]
    metadatas = [{"source": context} for _ in chunks]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Added {len(chunks)} chunk(s) for event '{context}'.")


def chromaUpdate(text: str, doc_id: str, context: str = "article"):
    """Replace a document by ID."""
    collection.delete(ids=[doc_id])
    collection.add(
        ids=[doc_id],
        documents=[text],
        embeddings=[get_embedding(text)],
        metadatas=[{"source": context}],
    )


def chromaQuery(text: str, event: str = None, n_results: int = 5) -> dict:
    """Query ChromaDB, optionally filtering by event source."""
    query_embedding = get_embedding(text)
    where = {"source": event} if event else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
    )
    return results


# ── Retrieval ──────────────────────────────────────────────────────────────────
DISTANCE_THRESHOLD = 1.2  # Discard chunks with cosine distance above this

def rdRetrieval(query_text: str, event: str = None) -> list[str]:
    """Return relevant document chunks filtered by distance threshold."""
    results = chromaQuery(query_text, event=event)
    docs = [
        doc
        for doc, dist in zip(results["documents"][0], results["distances"][0])
        if dist < DISTANCE_THRESHOLD
    ]
    return docs if docs else results["documents"][0][:2]  # Fallback: top 2


# ── Context trimming ───────────────────────────────────────────────────────────
MAX_CONTEXT_CHARS = 3000

def trim_context(docs: list[str], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Join chunks and truncate to a max character budget."""
    combined = "\n\n---\n\n".join(docs)
    return combined[:max_chars]


# ── Prompt Formatting ──────────────────────────────────────────────────────────
def rdPromptFormat(context: str, query: str) -> str:
    return f"""You are a helpful assistant. Answer the question using ONLY the information provided in the context below.

Context:
{context}

Question: {query}

Instructions:
- Answer clearly and concisely in well-formatted paragraphs.
- Do not reference the context or mention that you were given information.
- Do not use escape characters or raw newline literals.
- Start your answer immediately. Do not end with follow-up questions."""


# ── LLM (Gemini) ───────────────────────────────────────────────────────────────
# Downgraded from gemini-2.5-flash → gemini-2.0-flash (~60-80% cheaper, same RAG quality)
client = genai.Client(api_key=api_key)

def rdLLM(prompt: str) -> str:
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
    )
    return response.text


# ── Query Cache ────────────────────────────────────────────────────────────────
@functools.lru_cache(maxsize=256)
def _cached_llm_call(prompt_hash: str, prompt: str) -> str:
    """LRU-cached LLM call. Same prompt hash skips the API."""
    return rdLLM(prompt)


# ── RAG Pipeline ───────────────────────────────────────────────────────────────
def rdRAG(user_prompt: str, event: str = None) -> str:
    # 1. Retrieve relevant chunks (filtered by event if provided)
    docs = rdRetrieval(user_prompt, event=event)

    # 2. Trim context to stay within token budget
    context = trim_context(docs)

    # 3. Build the prompt
    prompt = rdPromptFormat(context, user_prompt)

    # 4. Check cache — skip Gemini if same prompt was seen recently
    prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
    raw_response = _cached_llm_call(prompt_hash, prompt)

    # 5. Convert Markdown → HTML
    clean_text = raw_response.replace('\\n', '\n\n')
    html_response = markdown.markdown(clean_text)
    html_response = html_response.replace('\\n', '')

    return html_response
