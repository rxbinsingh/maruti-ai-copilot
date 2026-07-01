"""
Maruti AI Copilot — Enterprise Knowledge & Document Intelligence
Single-file, fully local, fast CPU inference, long-term memory.
"""

import os
import json
import hashlib
import sqlite3
import re
import time
from pathlib import Path
from datetime import datetime

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")

import streamlit as st
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
import pdfplumber
import PyPDF2
from docx import Document
import pandas as pd

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
DOCS_DIR = BASE / "documents"
DATA_DIR = BASE / "data"
DB_PATH = DATA_DIR / "memory.db"
VECTOR_DIR = DATA_DIR / "vectorstore"

for d in [MODELS_DIR, DOCS_DIR, DATA_DIR, VECTOR_DIR]:
    d.mkdir(exist_ok=True)

# Find GGUF model file
MODEL_PATH = None
for f in MODELS_DIR.glob("*.gguf"):
    MODEL_PATH = str(f)
    break

SUPPORTED_EXTS = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".csv", ".txt", ".md", ".pptx"}


# ═══════════════════════════════════════════════════════════════════════════════
# LLM — llama.cpp direct inference
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_llm():
    """Load GGUF model via llama-cpp-python. Cached across reruns."""
    if not MODEL_PATH:
        return None
    try:
        from llama_cpp import Llama
        return Llama(
            model_path=MODEL_PATH,
            n_ctx=16384,       # 16K context for full documents
            n_threads=os.cpu_count(),
            n_gpu_layers=99,   # Offload all layers to GPU (NVIDIA T1000)
            verbose=False,
        )
    except Exception as e:
        st.error("llama-cpp-python could not load its native DLL.")
        st.code(
            "C:\\Users\\242322\\AppData\\Local\\Programs\\Python\\Python311\\python.exe "
            "-m pip uninstall -y llama-cpp-python\n"
            "C:\\Users\\242322\\AppData\\Local\\Programs\\Python\\Python311\\python.exe "
            "-m pip install --no-cache-dir --force-reinstall llama-cpp-python==0.3.28 "
            "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124"
        )
        st.caption("Also install Microsoft Visual C++ Redistributable 2015-2022 x64 if the DLL still cannot load.")
        raise RuntimeError(f"llama-cpp-python failed to load: {e}") from e


def llm_generate(prompt: str, max_tokens: int = 512) -> str:
    """Generate response from local LLM."""
    llm = load_llm()
    if not llm:
        return "ERROR: No model found in models/ folder. Place a .gguf file there."

    messages = [
        {"role": "system", "content": "Answer concisely based on context. Cite sources. If not in context, say so."},
        {"role": "user", "content": prompt}
    ]

    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.1,
        stream=False,
    )
    return response["choices"][0]["message"]["content"]


def llm_generate_stream(prompt: str, max_tokens: int = 1024):
    """Stream response token by token."""
    llm = load_llm()
    if not llm:
        yield "ERROR: No model found in models/ folder."
        return

    messages = [
        {"role": "system", "content": "You are a helpful knowledge assistant. Answer thoroughly based on the provided context. Use bullet points, headers, and structured formatting. Always cite sources when available."},
        {"role": "user", "content": prompt}
    ]

    for chunk in llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.1,
        stream=True,
    ):
        delta = chunk["choices"][0]["delta"]
        if "content" in delta:
            yield delta["content"]


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY — SQLite long-term memory
# ═══════════════════════════════════════════════════════════════════════════════

def init_db():
    """Initialize SQLite database for long-term memory."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""CREATE TABLE IF NOT EXISTS conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, user_msg TEXT, assistant_msg TEXT, sources TEXT
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, fact TEXT, source TEXT, category TEXT
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS file_index (
        path TEXT PRIMARY KEY, hash TEXT, indexed_at TEXT, chunks INTEGER
    )""")
    conn.commit()
    conn.close()


def save_conversation(user_msg: str, assistant_msg: str, sources: list = None):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("INSERT INTO conversations (timestamp, user_msg, assistant_msg, sources) VALUES (?,?,?,?)",
                 (datetime.now().isoformat(), user_msg, assistant_msg, json.dumps(sources or [])))
    conn.commit()
    conn.close()


def get_recent_conversations(n: int = 5) -> list:
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute("SELECT user_msg, assistant_msg FROM conversations ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    conn.close()
    return [(r[0], r[1]) for r in reversed(rows)]


def get_conversation_count() -> int:
    conn = sqlite3.connect(str(DB_PATH))
    count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    conn.close()
    return count


def save_file_index(path: str, file_hash: str, chunks: int):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("INSERT OR REPLACE INTO file_index (path, hash, indexed_at, chunks) VALUES (?,?,?,?)",
                 (path, file_hash, datetime.now().isoformat(), chunks))
    conn.commit()
    conn.close()


def get_indexed_files() -> dict:
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute("SELECT path, hash, chunks FROM file_index").fetchall()
    conn.close()
    return {r[0]: {"hash": r[1], "chunks": r[2]} for r in rows}


# ═══════════════════════════════════════════════════════════════════════════════
# DOCUMENT PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def extract_text(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    try:
        if ext == ".pdf":
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    t = page.extract_text()
                    if t:
                        text += f"\n[Page {i+1}]\n{t}\n"
            return text
        elif ext in (".docx", ".doc"):
            doc = Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        elif ext in (".xlsx", ".xls"):
            xl = pd.ExcelFile(file_path)
            text = ""
            for sheet in xl.sheet_names:
                df = pd.read_excel(xl, sheet_name=sheet)
                if not df.empty:
                    text += f"\n[Sheet: {sheet}]\n{df.to_string(index=False)}\n"
            return text
        elif ext == ".csv":
            return pd.read_csv(file_path, errors="ignore").to_string(index=False)
        elif ext == ".pptx":
            from pptx import Presentation
            prs = Presentation(file_path)
            text = ""
            for i, slide in enumerate(prs.slides):
                text += f"\n[Slide {i+1}]\n"
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        text += shape.text_frame.text + "\n"
            return text
        else:
            for enc in ["utf-8", "latin-1", "cp1252"]:
                try:
                    return Path(file_path).read_text(encoding=enc)
                except:
                    continue
    except Exception as e:
        return f"[Error extracting {file_path}: {e}]"
    return ""


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    """Simple word-based chunking with overlap."""
    if not text.strip():
        return []
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def file_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


# ═══════════════════════════════════════════════════════════════════════════════
# VECTOR STORE
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(
        path=str(VECTOR_DIR),
        settings=Settings(
            anonymized_telemetry=False,
            chroma_product_telemetry_impl="chroma_noop_telemetry.NoOpTelemetry",
        ),
    )
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=r"C:\Users\242322\.cache\huggingface\hub\all-MiniLM-L6-v2-main"
    )
    return client.get_or_create_collection(
        name="documents",
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )


def index_file(file_path: str):
    """Index a single file into the vector store."""
    collection = get_collection()
    rel_path = Path(file_path).name
    fh = file_hash(file_path)

    # Check if already indexed with same hash
    indexed = get_indexed_files()
    if rel_path in indexed and indexed[rel_path]["hash"] == fh:
        return 0  # already indexed

    # Remove old chunks
    try:
        existing = collection.get(where={"source": rel_path})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except:
        pass

    # Extract and chunk
    text = extract_text(file_path)
    chunks = chunk_text(text)
    if not chunks:
        return 0

    # Add to vector store
    ids = [f"{rel_path}::{i}" for i in range(len(chunks))]
    metadatas = [{"source": rel_path, "chunk_idx": i} for i in range(len(chunks))]
    collection.add(documents=chunks, ids=ids, metadatas=metadatas)

    # Track in SQLite
    save_file_index(rel_path, fh, len(chunks))
    return len(chunks)


def sync_all_documents():
    """Sync all files in documents/ folder."""
    total_new = 0
    for f in DOCS_DIR.rglob("*"):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
            n = index_file(str(f))
            total_new += n
    return total_new


def search(query: str, n_results: int = 5) -> list:
    """Search vector store."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    n = min(n_results, collection.count())
    results = collection.query(query_texts=[query], n_results=n)
    out = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        out.append({"text": doc, "source": meta["source"]})
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# RAG PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def answer_question(question: str) -> dict:
    """Full RAG: search → build context → generate."""
    # Search for relevant chunks
    results = search(question, n_results=3)
    context = ""
    sources = []
    if results:
        context_parts = []
        for r in results:
            # Limit each chunk to 200 words to stay within context window
            trimmed = " ".join(r["text"].split()[:200])
            context_parts.append(f"[Source: {r['source']}]\n{trimmed}")
            if r["source"] not in sources:
                sources.append(r["source"])
        context = "\n\n---\n\n".join(context_parts)

    # Build prompt with memory
    memory_context = ""
    recent = get_recent_conversations(3)
    if recent:
        memory_parts = [f"User: {u}\nAssistant: {a[:200]}" for u, a in recent]
        memory_context = "Recent conversation:\n" + "\n".join(memory_parts) + "\n\n"

    if context:
        prompt = f"""{memory_context}Context from documents:
{context}

Question: {question}

Answer based on the context above. Cite sources."""
    else:
        prompt = f"""{memory_context}Question: {question}

No relevant documents found. Answer from general knowledge or suggest uploading relevant documents."""

    # Generate
    response = llm_generate(prompt)

    # Save to memory
    save_conversation(question, response, sources)

    return {"response": response, "sources": sources}


# ═══════════════════════════════════════════════════════════════════════════════
# PDF EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def export_chat_pdf(messages) -> bytes:
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Maruti AI Copilot - Chat Export", ln=True, align="C")
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(0, 5, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")
    pdf.ln(5)

    for msg in messages:
        if msg["role"] == "user":
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(0, 0, 128)
            pdf.cell(0, 5, "USER:", ln=True)
        else:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(0, 100, 0)
            pdf.cell(0, 5, "ASSISTANT:", ln=True)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(0, 0, 0)
        text = msg["content"].encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 4, text)
        pdf.ln(3)

    return bytes(pdf.output())


# ═══════════════════════════════════════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(page_title="Maruti AI Copilot", page_icon="🏭", layout="wide")

# Init
init_db()

# Custom CSS
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp { font-family: 'Inter', sans-serif; }
.main-header { background: linear-gradient(135deg, #1a237e, #0d47a1); padding: 1.2rem; border-radius: 10px; margin-bottom: 1rem; }
.main-header h1 { color: #fff; font-size: 1.4rem; margin: 0; }
.main-header p { color: #bbdefb; font-size: 0.8rem; margin: 0.2rem 0 0 0; }
.secure-badge { background: #e8f5e9; border: 1px solid #a5d6a7; border-radius: 6px; padding: 0.4rem 0.8rem; font-size: 0.72rem; color: #2e7d32; margin-bottom: 0.8rem; }
.tab-content { min-height: 400px; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
</style>""", unsafe_allow_html=True)

# Header
st.markdown("""<div class="main-header"><h1>🏭 Maruti AI Copilot</h1><p>Enterprise Knowledge & Document Intelligence Platform</p></div>""", unsafe_allow_html=True)
st.markdown("""<div class="secure-badge">🔒 Fully Local — Zero data leaves this machine. No internet. No cloud. No telemetry.</div>""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 📁 Knowledge Base")

    # Upload
    uploaded = st.file_uploader("Upload Documents", type=[e.lstrip(".") for e in SUPPORTED_EXTS], accept_multiple_files=True)
    if uploaded:
        for f in uploaded:
            (DOCS_DIR / f.name).write_bytes(f.getbuffer())
        with st.spinner("Indexing..."):
            n = sync_all_documents()
        st.success(f"✓ Indexed {n} chunks")

    if st.button("🔄 Sync All", use_container_width=True):
        with st.spinner("Syncing..."):
            n = sync_all_documents()
        st.success(f"✓ {n} new chunks")

    # Stats
    collection = get_collection()
    indexed = get_indexed_files()
    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Files", len(indexed))
    c2.metric("Chunks", collection.count())
    st.metric("Memory", f"{get_conversation_count()} conversations")

    st.divider()
    st.markdown("### Indexed")
    for fname in sorted(indexed.keys()):
        ext = Path(fname).suffix.lower()
        icon = {"pdf": "📕", "docx": "📘", "xlsx": "📗", "pptx": "📙", "csv": "📊"}.get(ext.lstrip("."), "📄")
        st.text(f"{icon} {fname}")

    st.divider()
    if MODEL_PATH:
        st.caption(f"🤖 {Path(MODEL_PATH).stem}")
    else:
        st.error("No .gguf model in models/")
    st.caption(f"📂 {DOCS_DIR}")

# ─── Main Tabs ────────────────────────────────────────────────────────────────

tab_home, tab_chat, tab_compare, tab_video, tab_summarize, tab_sop, tab_report, tab_sap, tab_search = st.tabs(["🏠 Home", "💬 Chat", "📊 Excel ↔ PDF", "🎥 Video", "📝 Summarize", "📋 SOP Gen", "📑 Reports", "🏭 SAP Guide", "🔍 Search"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 0: HOME / DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

with tab_home:
    st.markdown("""
    ### Welcome to Maruti AI Copilot
    
    Your enterprise AI assistant for knowledge retrieval, document intelligence, and quality management.
    """)

    col1, col2, col3, col4 = st.columns(4)
    collection = get_collection()
    indexed = get_indexed_files()
    with col1:
        st.metric("📁 Documents", len(indexed))
    with col2:
        st.metric("🧩 Knowledge Chunks", collection.count())
    with col3:
        st.metric("💾 Conversations", get_conversation_count())
    with col4:
        st.metric("🤖 Model", Path(MODEL_PATH).stem[:15] if MODEL_PATH else "None")

    st.divider()

    st.markdown("### Platform Capabilities")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        **💬 Chat & Knowledge**
        - Ask questions about documents
        - Attach files inline
        - Long-term memory
        - Multi-format support
        """)
        st.markdown("""
        **📊 Excel ↔ PDF Reconciliation**
        - Upload scanned/native PDF + Excel
        - Auto-detect OCR errors
        - Sign, decimal, value corrections
        - Download corrected Excel
        """)
    with c2:
        st.markdown("""
        **🎥 Video Intelligence**
        - Audio transcription (Whisper)
        - Frame-by-frame OCR
        - Index into knowledge base
        - Q&A on video content
        """)
        st.markdown("""
        **📝 Document Summarizer**
        - Executive summaries
        - Key points extraction
        - Action item extraction
        - Any document format
        """)
    with c3:
        st.markdown("""
        **📋 SOP Generator**
        - From notes / steps
        - From documents
        - From video transcripts
        - PDF export
        """)
        st.markdown("""
        **📑 Report Generator**
        - Quality audit reports
        - Discrepancy reports
        - Executive summaries
        - Custom reports with PDF
        """)

    st.divider()
    st.markdown("""
    ### 🔒 Security
    - **100% Local** — No internet, no cloud, no APIs
    - **No Data Leakage** — All processing on-device
    - **Persistent Memory** — SQLite + ChromaDB local storage
    - **Enterprise Ready** — Runs on standard Windows laptops (8-16GB RAM)
    """)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: CHAT
# ═══════════════════════════════════════════════════════════════════════════════

with tab_chat:
    # Action bar
    c1, c2, c3 = st.columns([6, 1, 1])
    with c2:
        if st.session_state.get("messages") and len(st.session_state.get("messages", [])) > 0:
            pdf = export_chat_pdf(st.session_state.messages)
            st.download_button("📄 PDF", pdf, f"export_{datetime.now().strftime('%H%M')}.pdf", "application/pdf", use_container_width=True)
    with c3:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # File attachment in chat (compact)
    with st.expander("📎 Attach file to your message", expanded=False):
        chat_file = st.file_uploader(
            "attach",
            type=[e.lstrip(".") for e in SUPPORTED_EXTS] + ["mp4", "avi", "mov", "png", "jpg", "jpeg"],
            key="chat_attachment", label_visibility="collapsed"
        )

    # Chat
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if not st.session_state.messages:
        st.info("💡 Upload documents via the sidebar, then ask questions. Attach files directly using the 📎 above. I remember everything across sessions.")

    if prompt := st.chat_input("Ask anything about your documents..."):
        # Process attached file if any
        file_context = ""
        if chat_file:
            tmp_path = DOCS_DIR / chat_file.name
            tmp_path.write_bytes(chat_file.getbuffer())

            file_ext = Path(chat_file.name).suffix.lower()
            if file_ext in (".mp4", ".avi", ".mov"):
                # Video: transcribe audio
                try:
                    import whisper
                    model = whisper.load_model("tiny")
                    result = model.transcribe(str(tmp_path), language="en")
                    file_context = f"[Attached video: {chat_file.name}]\nTranscript: {result['text'][:1000]}"
                except Exception as e:
                    file_context = f"[Could not process video: {e}]"
            elif file_ext in (".png", ".jpg", ".jpeg"):
                # Image: OCR
                try:
                    from paddleocr import PaddleOCR
                    ocr = PaddleOCR(use_angle_cls=True, lang='en')
                    result = ocr.ocr(str(tmp_path), cls=True)
                    img_text = ""
                    if result and result[0]:
                        for line in result[0]:
                            img_text += line[1][0] + " "
                    file_context = f"[Attached image: {chat_file.name}]\nText in image: {img_text[:1000]}"
                except Exception as e:
                    file_context = f"[Could not OCR image: {e}]"
            else:
                # Document: extract text
                text = extract_text(str(tmp_path))
                if text:
                    file_context = f"[Attached file: {chat_file.name}]\nContent: {' '.join(text.split()[:500])}"
                    index_file(str(tmp_path))

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            if chat_file:
                st.caption(f"📎 {chat_file.name}")

        with st.chat_message("assistant"):
            results = search(prompt, n_results=3)
            context = ""
            sources = []
            if results:
                context_parts = []
                for r in results:
                    trimmed = " ".join(r["text"].split()[:200])
                    context_parts.append(f"[Source: {r['source']}]\n{trimmed}")
                    if r["source"] not in sources:
                        sources.append(r["source"])
                context = "\n\n---\n\n".join(context_parts)

            # Add file context
            if file_context:
                context = file_context + "\n\n---\n\n" + context if context else file_context

            memory_context = ""
            recent = get_recent_conversations(3)
            if recent:
                memory_parts = [f"User: {u}\nAssistant: {a[:100]}" for u, a in recent]
                memory_context = "Recent:\n" + "\n".join(memory_parts) + "\n\n"

            if context:
                full_prompt = f"""{memory_context}Context:
{context}

Question: {prompt}
Provide a detailed, structured answer based on the context. Cite sources."""
            else:
                full_prompt = f"""{memory_context}Question: {prompt}
No documents found. Answer from general knowledge or suggest uploading documents."""

            response_placeholder = st.empty()
            full_response = ""
            for token in llm_generate_stream(full_prompt):
                full_response += token
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)

            if sources:
                with st.expander("📎 Sources"):
                    for s in sources:
                        st.caption(s)

            save_conversation(prompt, full_response, sources)

        st.session_state.messages.append({"role": "assistant", "content": full_response})

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: EXCEL ↔ PDF COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

with tab_compare:
    st.markdown("### Excel Verification (Human-in-the-Loop)")
    st.caption("System flags suspicious cells. You review against the PDF and correct.")

    col_pdf, col_excel = st.columns(2)
    with col_pdf:
        pdf_file = st.file_uploader("Upload PDF (reference)", type=["pdf"], key="compare_pdf")
    with col_excel:
        excel_file = st.file_uploader("Upload Excel (to correct)", type=["xlsx", "xls"], key="compare_excel")

    if pdf_file and excel_file:
        # Show PDF for reference
        st.markdown("---")
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("#### PDF (Source of Truth)")
            # Display PDF pages as images
            import io
            import base64
            pdf_bytes = pdf_file.getvalue()
            b64 = base64.b64encode(pdf_bytes).decode()
            pdf_display = f'''<iframe src="data:application/pdf;base64,{b64}" width="100%" height="600" type="application/pdf"></iframe>'''
            st.markdown(pdf_display, unsafe_allow_html=True)

        with col_right:
            st.markdown("#### Flagged Cells (Review & Correct)")

            # Load Excel
            excel_bytes = io.BytesIO(excel_file.getvalue())
            df_excel = pd.read_excel(excel_bytes)

            # Also extract PDF text for matching
            pdf_bytes_io = io.BytesIO(pdf_file.getvalue())
            pdf_text = ""
            with pdfplumber.open(pdf_bytes_io) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        pdf_text += t + "\n"

            # Find columns
            cols_map = {}
            for c in df_excel.columns:
                cl = str(c).lower().strip()
                if "mic" in cl: cols_map["mic"] = c
                elif "parameter" in cl: cols_map["param"] = c
                elif "lower" in cl: cols_map["lower"] = c
                elif "upper" in cl: cols_map["upper"] = c
                elif "inspection item" in cl: cols_map["item"] = c

            mic_col = cols_map.get("mic")
            param_col = cols_map.get("param")
            item_col = cols_map.get("item")

            # Scan for suspicious cells
            suspicious = []
            for idx in range(len(df_excel)):
                mic = str(df_excel.at[idx, mic_col]).strip().upper() if mic_col else ""
                param = str(df_excel.at[idx, param_col]).strip() if param_col else ""
                item = str(df_excel.at[idx, item_col]).strip() if item_col else ""

                if param in ("nan", "None", ""):
                    continue

                reasons = []

                # DIMENSION: any X+Y should be X+/-Y
                if "DIMENSION" in mic:
                    if re.search(r'[\d.]+\+[\d.]+', param) and "+/-" not in param and "\u00b1" not in param:
                        reasons.append("+ should be +/- (tolerance)")

                # Yen symbol (OCR error for minus)
                if "\u00a5" in param:
                    reasons.append("\u00a5 symbol (likely minus sign)")

                # :selected: artifact
                if ":selected:" in param:
                    reasons.append("Contains :selected: artifact")

                # Merged numbers (3 digits where PDF has smaller)
                for num in re.findall(r'\b(\d{3})\b', param):
                    n = int(num)
                    if 100 < n < 999:
                        s1 = f"{num[:2]}+{num[2:]}"
                        if s1 in pdf_text or f"{num[:2]} " in pdf_text:
                            reasons.append(f"Possible merged number: {num}")

                # Encoding artifacts
                if any(c in param for c in ["\u00c2", "\u00c3", "\u00e2"]):
                    reasons.append("Encoding artifact detected")

                if reasons:
                    # Generate suggested fix
                    suggested = param
                    if "DIMENSION" in mic and re.search(r'[\d.]+\+[\d.]+', param) and "+/-" not in param:
                        tol_m = re.search(r'([\d.]+)\+([\d.]+)', param)
                        if tol_m:
                            suggested = param.replace(f"{tol_m.group(1)}+{tol_m.group(2)}", f"{tol_m.group(1)}\u00b1{tol_m.group(2)}")
                    if "\u00a5" in suggested:
                        suggested = suggested.replace("\u00a5", "-")
                    if ":selected:" in suggested:
                        suggested = suggested.replace(":selected:", "").strip()

                    # Calculate limits for DIMENSION rows
                    calc_target = None
                    calc_lower = None
                    calc_upper = None
                    calc_decimals = None

                    if "DIMENSION" in mic:
                        tol_m2 = re.search(r'([\d.]+)\s*[+\u00b1]\s*([\d.]+)', suggested)
                        if tol_m2:
                            tgt = float(tol_m2.group(1))
                            tol_val = float(tol_m2.group(2))
                            calc_target = tgt
                            calc_lower = round(tgt - tol_val, 4)
                            calc_upper = round(tgt + tol_val, 4)
                            # Decimal places = max decimals in target or tolerance
                            dec_t = len(tol_m2.group(1).split('.')[-1]) if '.' in tol_m2.group(1) else 0
                            dec_tol = len(tol_m2.group(2).split('.')[-1]) if '.' in tol_m2.group(2) else 0
                            calc_decimals = max(dec_t, dec_tol)

                    suspicious.append({
                        "idx": idx,
                        "row_num": idx + 1,
                        "mic": mic,
                        "item": item[:40],
                        "current": param,
                        "suggested": suggested,
                        "reasons": reasons,
                        "calc_target": calc_target,
                        "calc_lower": calc_lower,
                        "calc_upper": calc_upper,
                        "calc_decimals": calc_decimals,
                    })

            if suspicious:
                st.warning(f"Found {len(suspicious)} suspicious cells. Review each below:")

                # Initialize corrections in session state
                if "corrections" not in st.session_state:
                    st.session_state.corrections = {}

                for i, s in enumerate(suspicious):
                    with st.expander(f"Row {s['row_num']}: {s['item'][:30]} ({s['mic'][:10]})", expanded=(i < 5)):
                        st.markdown(f"**Current value:** `{s['current']}`")
                        st.markdown(f"**Issues:** {', '.join(s['reasons'])}")

                        corrected = st.text_input(
                            f"Correct value (Row {s['row_num']})",
                            value=s["suggested"],
                            key=f"fix_{s['idx']}"
                        )

                        # Editable lower/upper/target for DIMENSION rows
                        edit_target = s.get("calc_target")
                        edit_lower = s.get("calc_lower")
                        edit_upper = s.get("calc_upper")
                        edit_decimals = s.get("calc_decimals")

                        if edit_target is not None:
                            c1, c2, c3, c4 = st.columns(4)
                            with c1:
                                edit_lower = st.text_input("Lower", value=str(edit_lower) if edit_lower else "", key=f"lower_{s['idx']}")
                            with c2:
                                edit_target = st.text_input("Target", value=str(edit_target) if edit_target else "", key=f"target_{s['idx']}")
                            with c3:
                                edit_upper = st.text_input("Upper", value=str(edit_upper) if edit_upper else "", key=f"upper_{s['idx']}")
                            with c4:
                                edit_decimals = st.text_input("Dec.", value=str(edit_decimals) if edit_decimals else "", key=f"dec_{s['idx']}")

                        st.session_state.corrections[s["idx"]] = {
                            "param": corrected,
                            "target": edit_target,
                            "lower": edit_lower,
                            "upper": edit_upper,
                            "decimals": edit_decimals,
                        }

                st.markdown("---")
                if st.button("Apply All Corrections & Download", type="primary", use_container_width=True):
                    corrected_df = df_excel.copy()
                    applied = 0

                    # Find limit columns
                    lower_col = cols_map.get("lower")
                    upper_col = cols_map.get("upper")
                    target_col = None
                    decimal_col = None
                    for c in df_excel.columns:
                        cl = str(c).lower()
                        if "target" in cl: target_col = c
                        if "decimal" in cl: decimal_col = c

                    for idx, fix_data in st.session_state.corrections.items():
                        if isinstance(fix_data, dict):
                            new_param = fix_data["param"]
                            if new_param != str(df_excel.at[idx, param_col]):
                                corrected_df.at[idx, param_col] = new_param
                                applied += 1
                            # Fill calculated limits
                            if fix_data.get("target") is not None and target_col:
                                corrected_df.at[idx, target_col] = fix_data["target"]
                            if fix_data.get("lower") is not None and lower_col:
                                corrected_df.at[idx, lower_col] = fix_data["lower"]
                            if fix_data.get("upper") is not None and upper_col:
                                corrected_df.at[idx, upper_col] = fix_data["upper"]
                            if fix_data.get("decimals") is not None and decimal_col:
                                corrected_df.at[idx, decimal_col] = fix_data["decimals"]
                        else:
                            # Legacy: plain string
                            if fix_data != str(df_excel.at[idx, param_col]):
                                corrected_df.at[idx, param_col] = fix_data
                                applied += 1

                    st.success(f"Applied {applied} corrections")
                    output = io.BytesIO()
                    corrected_df.to_excel(output, index=False, engine="openpyxl")
                    st.download_button("Download Corrected Excel", output.getvalue(),
                                      f"corrected_{excel_file.name}",
                                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                      use_container_width=True)
            else:
                st.success("No suspicious cells found!")



# TAB 3: VIDEO INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════

with tab_video:
    st.markdown("### 🎥 Video Intelligence")
    st.caption("Upload a video — extracts audio transcript + visual text, then answer questions about it.")

    video_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov", "mkv", "webm"], key="video_upload")

    if video_file:
        import tempfile

        # Save video temporarily
        tmp_video = tempfile.NamedTemporaryFile(delete=False, suffix=f".{video_file.name.split('.')[-1]}")
        tmp_video.write(video_file.getvalue())
        tmp_video.close()

        st.video(video_file)

        if st.button("🎬 Process Video (Transcribe + OCR)", use_container_width=True, type="primary"):
            video_text = ""

            # ─── Audio Transcription ──────────────────────────────────────
            st.markdown("#### 🎤 Step 1: Transcribing audio...")
            try:
                import whisper
                with st.spinner("Loading Whisper model (first time takes a minute)..."):
                    model = whisper.load_model("tiny")  # tiny = fastest, ~39MB
                with st.spinner("Transcribing audio..."):
                    result = model.transcribe(tmp_video.name, language="en")
                    transcript = result["text"]
                    video_text += f"[AUDIO TRANSCRIPT]\n{transcript}\n\n"
                    st.success(f"Transcribed {len(transcript.split())} words")
                    with st.expander("📜 Full Transcript"):
                        st.text(transcript)
            except Exception as e:
                st.warning(f"Audio transcription failed: {e}")
                transcript = ""

            # ─── Visual Frame OCR ─────────────────────────────────────────
            st.markdown("#### 👁️ Step 2: Extracting text from video frames...")
            try:
                from moviepy import VideoFileClip
                from paddleocr import PaddleOCR
                import numpy as np

                clip = VideoFileClip(tmp_video.name)
                duration = clip.duration
                # Sample frames every 10 seconds
                sample_interval = 10
                n_frames = int(duration / sample_interval)
                n_frames = min(n_frames, 30)  # Cap at 30 frames

                ocr = PaddleOCR(use_angle_cls=True, lang='en')
                frame_texts = []

                progress = st.progress(0)
                for i in range(n_frames):
                    t = i * sample_interval
                    frame = clip.get_frame(t)
                    # OCR the frame
                    result = ocr.ocr(frame, cls=True)
                    frame_text = ""
                    if result and result[0]:
                        for line in result[0]:
                            frame_text += line[1][0] + " "
                    if frame_text.strip():
                        frame_texts.append(f"[Frame at {t}s] {frame_text.strip()}")
                    progress.progress((i + 1) / n_frames)

                clip.close()
                progress.empty()

                if frame_texts:
                    visual_text = "\n".join(frame_texts)
                    video_text += f"[VISUAL TEXT FROM FRAMES]\n{visual_text}\n"
                    st.success(f"OCR extracted text from {len(frame_texts)} frames")
                    with st.expander("👁️ Visual Text"):
                        st.text(visual_text)
                else:
                    st.info("No text detected in video frames.")

            except Exception as e:
                st.warning(f"Frame OCR failed: {e}")

            # ─── Index into knowledge base ────────────────────────────────
            if video_text.strip():
                st.markdown("#### 💾 Step 3: Indexing into knowledge base...")
                # Save as text file and index
                video_doc_path = DOCS_DIR / f"{video_file.name}.txt"
                video_doc_path.write_text(video_text, encoding="utf-8")
                n = index_file(str(video_doc_path))
                st.success(f"Indexed {n} chunks from video into knowledge base")

                # ─── Ask questions ────────────────────────────────────────
                st.markdown("#### 💬 Ask about this video:")
                video_q = st.text_input("What do you want to know?", key="video_question", placeholder="Summarize this video / What steps are shown? / What was discussed?")
                if video_q:
                    trimmed_context = " ".join(video_text.split()[:600])
                    vq_prompt = f"""Based on this video content:

{trimmed_context}

Question: {video_q}
Provide a detailed answer."""

                    answer_area = st.empty()
                    answer_text = ""
                    for token in llm_generate_stream(vq_prompt, max_tokens=1024):
                        answer_text += token
                        answer_area.markdown(answer_text + "▌")
                    answer_area.markdown(answer_text)
            else:
                st.error("Could not extract any content from the video.")

            # Cleanup
            try:
                os.unlink(tmp_video.name)
            except:
                pass

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: SUMMARIZE
# ═══════════════════════════════════════════════════════════════════════════════

with tab_summarize:
    st.markdown("### 📝 Document Summarizer")
    st.caption("Upload any document and get an instant structured summary with PDF export.")

    sum_file = st.file_uploader("Upload a document to summarize", type=[e.lstrip(".") for e in SUPPORTED_EXTS], key="summarize_file")

    if sum_file:
        # Save and extract
        tmp_path = DOCS_DIR / sum_file.name
        tmp_path.write_bytes(sum_file.getbuffer())
        text = extract_text(str(tmp_path))

        if text.strip():
            st.markdown(f"**Document:** {sum_file.name} ({len(text.split())} words)")
        else:
            # Try OCR for scanned PDFs
            if tmp_path.suffix.lower() == ".pdf":
                try:
                    from paddleocr import PaddleOCR
                    ocr = PaddleOCR(use_angle_cls=True, lang='en')
                    result = ocr.ocr(str(tmp_path), cls=True)
                    if result:
                        for page_result in result:
                            if page_result:
                                for line in page_result:
                                    text += line[1][0] + " "
                    if text.strip():
                        st.info("📷 Scanned PDF detected — used OCR to extract text")
                except Exception as e:
                    st.warning(f"OCR failed: {e}")

        if text.strip():
            st.markdown(f"**Document:** {sum_file.name} ({len(text.split())} words)")

            with st.expander("📄 Full Text Preview", expanded=False):
                st.text(text[:5000])

            summary_type = st.selectbox("Summary Type", ["Executive Summary", "Key Points", "Detailed", "Action Items"], key="sum_type")

            if st.button("📝 Generate Summary", type="primary", key="btn_summarize"):
                trimmed = " ".join(text.split()[:800])

                type_prompts = {
                    "Executive Summary": "Write a concise executive summary (3-5 paragraphs) of this document:",
                    "Key Points": "Extract the key points from this document as a bullet-point list:",
                    "Detailed": "Provide a detailed summary covering all major sections of this document:",
                    "Action Items": "Extract all action items, deadlines, and responsibilities from this document:",
                }

                sum_prompt = f"""{type_prompts[summary_type]}

DOCUMENT:
{trimmed}

Provide the {summary_type.lower()}:"""

                st.markdown(f"#### {summary_type}")
                sum_area = st.empty()
                sum_text = ""
                for token in llm_generate_stream(sum_prompt, max_tokens=1024):
                    sum_text += token
                    sum_area.markdown(sum_text + "▌")
                sum_area.markdown(sum_text)

                # PDF download - professional formatting
                from fpdf import FPDF
                pdf = FPDF()
                pdf.set_auto_page_break(auto=True, margin=15)
                pdf.add_page()
                
                # Header
                pdf.set_font("Helvetica", "B", 16)
                pdf.set_text_color(26, 35, 126)
                title_text = f"{summary_type}"
                pdf.cell(0, 10, title_text, ln=True, align="C")
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(100, 100, 100)
                doc_name = sum_file.name.encode("latin-1", "replace").decode("latin-1")
                pdf.cell(0, 6, f"Document: {doc_name}", ln=True, align="C")
                pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Maruti AI Copilot", ln=True, align="C")
                pdf.ln(5)
                pdf.set_draw_color(26, 35, 126)
                pdf.line(10, pdf.get_y(), 200, pdf.get_y())
                pdf.ln(8)
                
                # Body - render markdown-like formatting
                pdf.set_text_color(0, 0, 0)
                for line in sum_text.split("\n"):
                    safe = line.encode("latin-1", "replace").decode("latin-1").strip()
                    if not safe:
                        pdf.ln(3)
                        continue
                    
                    # Headers (## or **)
                    if safe.startswith("##") or safe.startswith("**"):
                        clean = safe.replace("#", "").replace("**", "").strip()
                        pdf.set_font("Helvetica", "B", 11)
                        pdf.set_text_color(26, 35, 126)
                        pdf.ln(3)
                        pdf.multi_cell(0, 6, clean)
                        pdf.ln(2)
                        pdf.set_text_color(0, 0, 0)
                    # Bullet points
                    elif safe.startswith("- ") or safe.startswith("* ") or safe.startswith("  -"):
                        pdf.set_font("Helvetica", "", 9)
                        bullet_text = "  - " + safe.lstrip("-* ").strip()
                        try:
                            pdf.multi_cell(0, 5, bullet_text)
                        except:
                            pass
                    # Numbered items
                    elif len(safe) > 1 and safe[0].isdigit() and safe[1] in ".)" :
                        pdf.set_font("Helvetica", "", 9)
                        pdf.multi_cell(0, 5, "  " + safe)
                    # Regular text
                    else:
                        pdf.set_font("Helvetica", "", 9)
                        try:
                            pdf.multi_cell(0, 5, safe)
                        except:
                            # Handle overly long words
                            for chunk in [safe[i:i+80] for i in range(0, len(safe), 80)]:
                                pdf.multi_cell(0, 5, chunk)
                
                # Footer
                pdf.ln(10)
                pdf.set_draw_color(200, 200, 200)
                pdf.line(10, pdf.get_y(), 200, pdf.get_y())
                pdf.ln(5)
                pdf.set_font("Helvetica", "I", 7)
                pdf.set_text_color(150, 150, 150)
                pdf.cell(0, 4, "Internal Use Only - Maruti Suzuki India Ltd. - Quality Management Department", ln=True, align="C")
                
                st.download_button("📥 Download Summary as PDF", bytes(pdf.output()),
                                  f"Summary_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf", "application/pdf")

                # Also index the document
                index_file(str(tmp_path))
        else:
            st.warning("Could not extract text from this file.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5: SOP GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

with tab_sop:
    st.markdown("### 📋 SOP Generator")
    st.caption("Generate a Standard Operating Procedure from any input — text, document, or video transcript.")

    sop_method = st.radio("Input method:", ["Type/paste steps", "From uploaded document", "From video transcript"], horizontal=True, key="sop_method")

    if sop_method == "Type/paste steps":
        sop_input = st.text_area("Enter the process steps or rough notes:", height=200,
                                 placeholder="1. Open QA01\n2. Enter material number\n3. Select inspection type...")
        sop_title = st.text_input("SOP Title:", placeholder="e.g. Goods Receipt Inspection Procedure")

        if sop_input and st.button("📋 Generate SOP", type="primary", key="gen_sop_text"):
            sop_prompt = f"""Generate a professional Standard Operating Procedure (SOP) document.

Title: {sop_title or 'Standard Operating Procedure'}

Raw input/steps:
{sop_input}

Format the SOP with:
- Document header (Title, Version, Date, Department)
- Purpose/Objective section
- Scope
- Responsibilities
- Numbered procedure steps (detailed, clear)
- Safety/Quality notes
- References

Make it professional and ready to print."""

            sop_area = st.empty()
            sop_text = ""
            for token in llm_generate_stream(sop_prompt, max_tokens=600):
                sop_text += token
                sop_area.markdown(sop_text + "▌")
            sop_area.markdown(sop_text)

            # Export as PDF
            from fpdf import FPDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, sop_title or "Standard Operating Procedure", ln=True, align="C")
            pdf.ln(5)
            pdf.set_font("Helvetica", "", 9)
            for line in sop_text.split("\n"):
                safe_line = line.encode("latin-1", "replace").decode("latin-1")
                pdf.multi_cell(0, 5, safe_line)
            st.download_button("📥 Download SOP as PDF", bytes(pdf.output()),
                              f"SOP_{datetime.now().strftime('%Y%m%d')}.pdf", "application/pdf")

    elif sop_method == "From uploaded document":
        sop_doc = st.file_uploader("Upload source document", type=[e.lstrip(".") for e in SUPPORTED_EXTS], key="sop_doc")
        if sop_doc and st.button("📋 Generate SOP from Document", type="primary", key="gen_sop_doc"):
            tmp = DOCS_DIR / sop_doc.name
            tmp.write_bytes(sop_doc.getbuffer())
            text = extract_text(str(tmp))
            trimmed = " ".join(text.split()[:600])

            sop_prompt = f"""Convert this document content into a professional Standard Operating Procedure (SOP):

DOCUMENT CONTENT:
{trimmed}

Generate a complete SOP with: Title, Purpose, Scope, Responsibilities, Step-by-step Procedure, Quality Notes, References."""

            sop_area = st.empty()
            sop_text = ""
            for token in llm_generate_stream(sop_prompt, max_tokens=600):
                sop_text += token
                sop_area.markdown(sop_text + "▌")
            sop_area.markdown(sop_text)

    elif sop_method == "From video transcript":
        st.info("Process a video in the Video Intelligence tab first. Then its transcript will be available here.")
        # Check if any video transcripts exist
        video_docs = [f for f in DOCS_DIR.glob("*.mp4.txt")] + [f for f in DOCS_DIR.glob("*.avi.txt")]
        if video_docs:
            selected = st.selectbox("Select video transcript:", [f.name for f in video_docs])
            if selected and st.button("📋 Generate SOP from Video", type="primary", key="gen_sop_vid"):
                text = (DOCS_DIR / selected).read_text(encoding="utf-8")
                trimmed = " ".join(text.split()[:600])
                sop_prompt = f"""Convert this video transcript into a professional SOP:

TRANSCRIPT:
{trimmed}

Generate: Title, Purpose, Step-by-step Procedure, Safety Notes."""
                sop_area = st.empty()
                sop_text = ""
                for token in llm_generate_stream(sop_prompt, max_tokens=600):
                    sop_text += token
                    sop_area.markdown(sop_text + "▌")
                sop_area.markdown(sop_text)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6: REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

with tab_report:
    st.markdown("### 📑 Report Generator")
    st.caption("Generate professional PDF reports from your data and documents.")

    report_type = st.selectbox("Report Type:", [
        "Quality Audit Report",
        "Discrepancy Report",
        "Executive Summary",
        "Meeting Minutes",
        "Custom Report"
    ])

    report_title = st.text_input("Report Title:", value=report_type)
    report_input = st.text_area("Input data / notes / paste content:", height=150,
                                placeholder="Paste your findings, data, or notes here...")

    report_doc = st.file_uploader("Or upload a source document:", type=[e.lstrip(".") for e in SUPPORTED_EXTS], key="report_doc")

    if st.button("📑 Generate Report", type="primary", key="gen_report"):
        source_text = report_input
        if report_doc:
            tmp = DOCS_DIR / report_doc.name
            tmp.write_bytes(report_doc.getbuffer())
            source_text += "\n\n" + " ".join(extract_text(str(tmp)).split()[:500])

        if source_text.strip():
            report_prompt = f"""Generate a professional {report_type} document.

Title: {report_title}
Date: {datetime.now().strftime('%Y-%m-%d')}

SOURCE DATA:
{source_text[:1500]}

Format with:
- Header (Title, Date, Prepared By, Department)
- Executive Summary
- Findings / Key Points
- Detailed Analysis
- Recommendations
- Conclusion
- Sign-off section

Be thorough and professional."""

            report_area = st.empty()
            report_text = ""
            for token in llm_generate_stream(report_prompt, max_tokens=600):
                report_text += token
                report_area.markdown(report_text + "▌")
            report_area.markdown(report_text)

            # PDF export
            from fpdf import FPDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(0, 10, report_title, ln=True, align="C")
            pdf.set_font("Helvetica", "", 8)
            pdf.cell(0, 5, f"Date: {datetime.now().strftime('%Y-%m-%d')} | Generated by Maruti AI Copilot", ln=True, align="C")
            pdf.ln(10)
            pdf.set_font("Helvetica", "", 9)
            for line in report_text.split("\n"):
                safe = line.encode("latin-1", "replace").decode("latin-1")
                pdf.multi_cell(0, 5, safe)
            st.download_button("📥 Download Report PDF", bytes(pdf.output()),
                              f"{report_type.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf", "application/pdf")
        else:
            st.warning("Please provide input data or upload a document.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7: SAP ASSISTANT
# ═══════════════════════════════════════════════════════════════════════════════

with tab_sap:
    st.markdown("### 🏭 SAP QM Quick Reference")
    st.caption("Quick lookup for SAP Quality Management transactions, workflows, and troubleshooting.")

    sap_category = st.selectbox("Category:", [
        "Transaction Codes (T-Codes)",
        "Common Workflows",
        "Troubleshooting",
        "Ask a SAP Question"
    ])

    if sap_category == "Transaction Codes (T-Codes)":
        sap_data = {
            "T-Code": ["QA01", "QA02", "QA03", "QM01", "QM02", "QM03", "QE01", "QE51N", "QP01", "QP02", "QS21", "QS23", "QA11", "QA32", "QA33"],
            "Description": [
                "Create Inspection Lot", "Change Inspection Lot", "Display Inspection Lot",
                "Create Quality Notification", "Change Quality Notification", "Display Quality Notification",
                "Record Results", "Record Results (New)", "Create Inspection Plan", "Change Inspection Plan",
                "Create Catalog", "Create Code Group", "Record Usage Decision",
                "Inspection Lot List", "Quality Notification List"
            ],
            "Module": ["QM-IM", "QM-IM", "QM-IM", "QM-QN", "QM-QN", "QM-QN", "QM-IM", "QM-IM", "QM-PT", "QM-PT", "QM-CA", "QM-CA", "QM-IM", "QM-IM", "QM-QN"]
        }
        st.dataframe(pd.DataFrame(sap_data), use_container_width=True, hide_index=True)

        selected_tcode = st.text_input("Enter T-Code for detailed explanation:", placeholder="e.g. QA01")
        if selected_tcode and st.button("Explain", key="explain_tcode"):
            tcode_prompt = f"""Explain SAP transaction {selected_tcode.upper()} in detail:
- What it does
- Navigation path
- Required fields
- Prerequisites
- Common errors and solutions
- Tips for efficient use"""
            area = st.empty()
            txt = ""
            for token in llm_generate_stream(tcode_prompt):
                txt += token
                area.markdown(txt + "▌")
            area.markdown(txt)

    elif sap_category == "Common Workflows":
        workflows = [
            "Goods Receipt Inspection (GR → QA01 → QE01 → QA11)",
            "Customer Complaint (QM01 → Investigation → CAPA → Close)",
            "Vendor Evaluation (QM01 Q2 → Score → Block/Approve)",
            "In-Process Inspection (Production → QA01 → QE01 → Decision)",
            "Calibration Management (Equipment → PM01 → QM)",
        ]
        selected_wf = st.selectbox("Select workflow:", workflows)
        if st.button("📖 Explain Workflow", key="explain_wf"):
            wf_prompt = f"""Explain this SAP QM workflow step by step:
{selected_wf}

For each step provide: Transaction code, what to do, key fields, decision points, and what happens next."""
            area = st.empty()
            txt = ""
            for token in llm_generate_stream(wf_prompt):
                txt += token
                area.markdown(txt + "▌")
            area.markdown(txt)

    elif sap_category == "Troubleshooting":
        issues = [
            "Inspection lot not created automatically on GR",
            "Cannot record results - inspection lot locked",
            "Quality notification stuck in status",
            "Inspection plan not found for material",
            "Usage decision cannot be made",
            "Custom issue (type below)"
        ]
        selected_issue = st.selectbox("Common issue:", issues)
        custom_issue = ""
        if "Custom" in selected_issue:
            custom_issue = st.text_input("Describe your issue:")

        issue_text = custom_issue if custom_issue else selected_issue
        if issue_text and st.button("🔧 Troubleshoot", key="troubleshoot"):
            ts_prompt = f"""Troubleshoot this SAP QM issue:
"{issue_text}"

Provide:
1. Possible root causes (ranked by likelihood)
2. Step-by-step solution for each cause
3. Relevant T-codes to check
4. Preventive measures"""
            area = st.empty()
            txt = ""
            for token in llm_generate_stream(ts_prompt):
                txt += token
                area.markdown(txt + "▌")
            area.markdown(txt)

    elif sap_category == "Ask a SAP Question":
        sap_q = st.text_input("Ask any SAP QM question:", placeholder="e.g. How to configure inspection type 01?")
        if sap_q and st.button("Ask", key="ask_sap"):
            area = st.empty()
            txt = ""
            for token in llm_generate_stream(f"SAP QM Expert Question: {sap_q}\n\nProvide a detailed, practical answer with T-codes and steps."):
                txt += token
                area.markdown(txt + "▌")
            area.markdown(txt)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 8: SEARCH
# ═══════════════════════════════════════════════════════════════════════════════

with tab_search:
    st.markdown("### 🔍 Enterprise Document Search")
    query = st.text_input("Search across all documents", placeholder="e.g. tolerance values, vendor specs, quality standards...")

    if query:
        results = search(query, n_results=10)
        if results:
            st.markdown(f"**{len(results)} results found:**")
            for i, r in enumerate(results):
                with st.expander(f"📎 {r['source']} — Match {i+1}"):
                    st.markdown(r["text"][:500])
        else:
            st.warning("No results. Upload documents first.")

# Footer
st.markdown("---")
st.caption("Maruti AI Copilot • Fully Local • No Data Leakage • Enterprise Use Only")
