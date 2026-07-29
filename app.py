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
import logging
import warnings
from pathlib import Path
from datetime import datetime

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")

# Suppress noisy pdfplumber / pdfminer warnings (CropBox, MediaBox, etc.)
logging.getLogger("pdfminer").setLevel(logging.ERROR)
logging.getLogger("pdfplumber").setLevel(logging.ERROR)
# Suppress pdf2image / PIL verbose output
logging.getLogger("pdf2image").setLevel(logging.ERROR)
logging.getLogger("PIL").setLevel(logging.ERROR)
# Suppress paddleocr / paddle verbose output
logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("paddle").setLevel(logging.ERROR)
logging.getLogger("paddleocr").setLevel(logging.ERROR)
os.environ["PADDLE_PDL_LOGLEVEL"] = "4"   # 4 = ERROR only
warnings.filterwarnings("ignore", category=UserWarning)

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
    """Load GGUF model via llama-cpp-python. Cached across reruns.

    On the 8GB T1000, a 32K context + weights + a resident OCR model overflows
    VRAM and llama.cpp fails with "Failed to create llama_context". So we start
    at a modest 8K context with flash-attention (small KV cache) and degrade
    gracefully — fewer GPU layers, smaller context, finally CPU-only — until one
    configuration successfully creates a context.
    """
    if not MODEL_PATH:
        return None

    try:
        from llama_cpp import Llama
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
        raise RuntimeError(f"llama-cpp-python failed to load (DLL): {e}") from e

    # (n_ctx, n_gpu_layers, flash_attn) — tried in order, first that works wins.
    attempts = [
        (8192, 99, True),    # all layers on GPU, 8K ctx, flash-attn (fits 8GB)
        (8192, 99, False),   # some builds don't support flash-attn
        (8192, 20, False),   # partial offload if full doesn't fit (e.g. Surya resident)
        (4096, 20, False),
        (8192, 0,  False),   # CPU-only fallback: slow but always loads
    ]
    last_err = None
    for n_ctx, n_gpu, flash in attempts:
        try:
            kwargs = dict(
                model_path=MODEL_PATH,
                n_ctx=n_ctx,
                n_threads=os.cpu_count(),
                n_gpu_layers=n_gpu,
                verbose=False,
            )
            if flash:
                kwargs["flash_attn"] = True
            return Llama(**kwargs)
        except Exception as e:
            last_err = e
            continue

    st.error("Could not create a llama context — likely out of VRAM on the 8GB GPU.")
    st.caption("Close other GPU apps, or reduce load: the loader already tries CPU-only as a last resort.")
    raise RuntimeError(f"llama-cpp-python failed to load: {last_err}") from last_err


def llm_generate(prompt: str, max_tokens: int = 512) -> str:
    """Generate response from local LLM."""
    llm = load_llm()
    if not llm:
        return "ERROR: No model found in models/ folder. Place a .gguf file there."

    messages = [
        {"role": "system", "content": (
            "You are an expert document analyst for Maruti Suzuki quality management. "
            "The context below was extracted from scanned PDFs using OCR — there may be minor character errors "
            "(e.g. '0' vs 'O', '1' vs 'l', slight symbol errors). "
            "Reason through these carefully and extract the correct meaning. "
            "Answer ONLY from the provided context. Be specific and complete. "
            "Quote exact values, numbers, part numbers, and specifications. "
            "Cite the source document name for every fact. "
            "If a value looks like an OCR error, note it but still provide the best interpretation."
        )},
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
        {"role": "system", "content": (
            "You are an expert document analyst for Maruti Suzuki quality management. "
            "The context below was extracted from scanned PDFs using OCR — there may be minor character errors "
            "(e.g. '0' vs 'O', '1' vs 'l', slight symbol errors). "
            "Reason through these carefully and extract the correct meaning. "
            "Answer ONLY from the provided context. Be specific, accurate, and thorough. "
            "Quote exact values, numbers, part numbers, and specifications. "
            "Use structured formatting with headers and bullet points where helpful. "
            "Always cite which document each fact comes from. "
            "If a value looks like an OCR error, note it but still provide the best interpretation."
        )},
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

def _parse_paddle_result(result) -> str:
    """Parse PaddleOCR 2.x ocr() result into plain text. Kept for compatibility."""
    text = ""
    if not result:
        return text
    try:
        for page in result:
            if not page:
                continue
            for line in page:
                if line and len(line) >= 2:
                    t = line[1]
                    if isinstance(t, (list, tuple)) and len(t) >= 1:
                        text += str(t[0]) + " "
                    elif isinstance(t, str):
                        text += t + " "
    except Exception:
        pass
    return text


def _clean_ocr_text(text: str) -> str:
    """Post-process OCR output to fix common scanning errors on industrial docs.
    Specifically tuned for Maruti Inspection Standard (MIS) format documents.
    """
    if not text:
        return text

    import re

    # ── Special character fixes ──────────────────────────────────────────
    text = text.replace("¥", "-")
    text = text.replace("+/-", "±").replace("+ /-", "±").replace("+/ -", "±")
    text = text.replace("=/=", "±")
    text = text.replace(":selected:", "").replace(":unselected:", "")
    text = text.replace("\u00c2\u00b1", "±")
    text = text.replace("\u00e2\u0080\u009c", '"').replace("\u00e2\u0080\u009d", '"')

    # ── Diameter symbol fix (Ø misread as 0) ─────────────────────────────
    # "07.0±0.15" → "Ø7.0±0.15",  "09 min" → "Ø9 min"
    text = re.sub(r'\b0(\d+\.\d+\s*[±+\-])', r'Ø\1', text)
    text = re.sub(r'\b0(\d+)\s*(min|max|MIN|MAX)\b', r'Ø\1 \2', text)

    # ── Sampling notation fix (n-S → n=5) ────────────────────────────────
    text = re.sub(r'\bn-S/', 'n=5/', text)
    text = re.sub(r'\bn-S\b', 'n=5', text)
    text = re.sub(r'\bn-(\d+)/', r'n=\1/', text)

    # ── Tolerance fix: "31.1 +0.3" → "31.1 ±0.3" ────────────────────────
    text = re.sub(r'(\d+\.?\d*)\s*\+\s*(\d+\.?\d*)', r'\1 ±\2', text)

    # ── Line-by-line cleanup ─────────────────────────────────────────────
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            cleaned.append("")
            continue

        # Keep lines that have recognizable MIS document keywords
        keywords = [
            "inspection", "criteria", "measure", "check", "test", "visual",
            "dimension", "appearance", "material", "treatment", "plating",
            "hardness", "surface", "performance", "load", "receipt", "final",
            "process", "lot", "sampling", "method", "tool", "plan", "stage",
            "maruti", "mis", "vendor", "approved", "prepared", "revision",
            "part", "model", "burr", "crack", "rust", "damage", "riveting",
            "vernier", "gauge", "tester", "chamber", "lab", "report",
            "min", "max", "nom", "dia", "width", "height", "hole", "chamfer",
            "strike", "arm", "mtg", "cd", "hrc", "spcc", "scm",
        ]
        line_lower = line.lower()
        has_keyword = any(kw in line_lower for kw in keywords)

        # Keep lines with numeric measurement patterns (dimension specs)
        has_measurement = bool(re.search(
            r'\d+\.?\d*\s*[±+\-]\s*\d+\.?\d*|'  # tolerance: 31.1 ±0.3
            r'\d+\s*(?:min|max|MIC|HRC|KN|hrs?)\b|'  # value with unit
            r'n\s*[-=]\s*\d+|'  # sampling: n=5, n-5
            r'\d{2,}\s*(?:mm|cm|%)',  # measurement with unit
            line, re.IGNORECASE
        ))

        # Keep if it has keywords or measurements
        if has_keyword or has_measurement:
            cleaned.append(line)
            continue

        # For other lines: filter by alphanumeric ratio
        alnum = sum(1 for c in line if c.isalnum() or c in " .,±+\-/%:()")
        ratio = alnum / len(line) if line else 0

        # Lines with good ratio AND reasonable length → keep
        if ratio >= 0.6 and len(line) >= 4:
            cleaned.append(line)
        elif ratio >= 0.4 and len(line) >= 10:
            cleaned.append(line)
        # else: skip garbage

    text = "\n".join(cleaned)

    # ── Normalize whitespace ─────────────────────────────────────────────
    text = re.sub(r' {3,}', '  ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def _preprocess_image_for_ocr(img_array):
    """Minimal preprocessing — grayscale + gentle denoise + contrast stretch only.
    No binarization or aggressive transforms that destroy text on bad scans.
    """
    import cv2
    import numpy as np

    img = img_array.copy()
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    # Upscale only if too small
    h, w = gray.shape
    if w < 1600:
        scale = 1600 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Gentle denoise (searchWindow trimmed 21->11 — NL-means cost scales with its square)
    gray = cv2.fastNlMeansDenoising(gray, h=7, templateWindowSize=7, searchWindowSize=11)

    # Contrast stretch — helps faded text
    p2, p98 = np.percentile(gray, 2), np.percentile(gray, 98)
    if p98 > p2:
        gray = np.clip((gray.astype(np.float32) - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)

    # Return as RGB (needed by some OCR engines)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


@st.cache_resource
def _get_surya_predictors():
    """Load & cache Surya detection + recognition predictors.
    These are heavy models — instantiate ONCE, reuse across reruns/files.
    """
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    return DetectionPredictor(), RecognitionPredictor()


def _ocr_pdf(file_path: str, dpi: int = 300, preprocess: bool = True) -> str:
    """OCR a bad-quality scanned PDF.

    Engine priority:
    1. Surya OCR  — best accuracy (2x Tesseract), pure pip, works offline
    2. docTR      — deep learning document OCR, excellent on degraded docs
    3. EasyOCR    — fallback, decent accuracy

    dpi:        render resolution. 300 = best quality, 200 = ~2x faster.
    preprocess: apply denoise/contrast (slower, helps bad scans). Off = faster.
    """
    text = ""
    import fitz  # PyMuPDF
    import numpy as np
    from PIL import Image

    # Render all pages first
    doc = fitz.open(file_path)
    pages_rgb = []
    for page in doc:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
        if preprocess:
            try:
                arr = _preprocess_image_for_ocr(arr)
            except Exception:
                pass
        pages_rgb.append(arr)
    doc.close()

    if not pages_rgb:
        return text

    # ── Engine 1: Surya OCR (best for documents) ──────────────────────────
    try:
        from PIL import Image as PILImage

        det_predictor, rec_predictor = _get_surya_predictors()  # cached
        imgs = [PILImage.fromarray(a) for a in pages_rgb]

        # Batch all pages in one call (much faster than per-page on GPU).
        # Fall back to per-page if the batched call is unsupported.
        try:
            det_results = det_predictor(imgs)
            rec_results = rec_predictor(imgs, layout_results=det_results)
        except Exception:
            rec_results = []
            for img in imgs:
                dr = det_predictor([img])
                rec_results.extend(rec_predictor([img], layout_results=dr))

        for i, ocr_page in enumerate(rec_results):
            page_text = ""
            if hasattr(ocr_page, 'text_lines') and ocr_page.text_lines:
                for line in ocr_page.text_lines:
                    if getattr(line, 'text', None):
                        page_text += line.text + " "
            if page_text.strip():
                text += f"\n[Page {i+1}]\n{_clean_ocr_text(page_text.strip())}\n"

        return text

    except ImportError:
        pass  # surya not installed, try next
    except Exception:
        pass  # surya failed, try next

    # ── Engine 2: docTR (deep learning document OCR) ──────────────────────
    try:
        from doctr.models import ocr_predictor
        from doctr.io import DocumentFile
        import tempfile, os

        model = ocr_predictor(pretrained=True)

        for i, arr in enumerate(pages_rgb):
            # docTR needs image files or numpy arrays
            img = Image.fromarray(arr)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                img.save(tmp.name)
                tmp_path = tmp.name
            try:
                doc_input = DocumentFile.from_images([tmp_path])
                result = model(doc_input)
                page_text = ""
                for block in result.pages[0].blocks:
                    for line in block.lines:
                        for word in line.words:
                            page_text += word.value + " "
                        page_text += "\n"
                if page_text.strip():
                    text += f"\n[Page {i+1}]\n{_clean_ocr_text(page_text.strip())}\n"
            finally:
                os.unlink(tmp_path)
        return text

    except ImportError:
        pass  # doctr not installed
    except Exception:
        pass

    # ── Engine 3: EasyOCR (fallback) ──────────────────────────────────────
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)

        for i, arr in enumerate(pages_rgb):
            results = reader.readtext(arr, detail=0, paragraph=False)
            page_text = " ".join(results)
            if page_text.strip():
                text += f"\n[Page {i+1}]\n{_clean_ocr_text(page_text.strip())}\n"
        return text

    except ImportError:
        text = "[OCR unavailable: install surya-ocr — pip install surya-ocr]"
    except Exception as e:
        text = f"[OCR error: {e}]"

    return text


def _llm_clean_ocr(ocr_text: str, file_path: str = "") -> str:
    """Use the local LLM to reconstruct clean structured text from noisy OCR output.
    
    For MIS/inspection documents: asks the LLM to extract each inspection row
    as clean structured text, correcting OCR errors using context.
    Processes page by page to stay within context window.
    """
    llm = load_llm()
    if not llm:
        return ""  # no LLM available, return empty to fall back to raw OCR

    pages = ocr_text.split("[Page ")
    cleaned_pages = []

    for page_block in pages:
        if not page_block.strip():
            continue

        # Limit page text to ~1500 words to stay within context
        words = page_block.split()
        if len(words) > 1500:
            page_block = " ".join(words[:1500])

        prompt = f"""The following text was extracted from a scanned Maruti Inspection Standard (MIS) document using OCR.
The OCR has errors — wrong characters, garbled words, broken numbers.

KNOWN OCR ERRORS TO FIX:
- "0" before a decimal number in a dimension spec = "Ø" (diameter symbol). e.g. "07.0±0.15" → "Ø7.0±0.15", "09 min" → "Ø9 min"
- "n-S/Lot" or "n-S/ Lot" = "n=5/Lot" (S misread as 5)
- "n-2/" = "n=2/", "n-1/" = "n=1/" (dash misread, should be equals)
- "+0.X" after a number = "±0.X" (tolerance, not addition)
- "NPROCESS" or "IN PROCESS;" = "IN PROCESS"
- "FINAi" or "FJNAL" or "FINAI" = "FINAL"
- "VETHOD" = "METHOD", "REVARKS" = "REMARKS", "SAYPLiNG" = "SAMPLING"
- "ViSia" or "Visuai" = "Visual"
- "Vemier" or "Vemnier" = "Vernier"
- "MFZn8CH" = "MFZn8 (Zinc plating code)"
- "MEASIJRE" or "MEAURE" = "MEASURE"

Your task: Extract ONLY the actual inspection data as clean structured text.
Format each row as: [Item No] | [Inspection Item] | [Criteria/Specification] | [Method] | [Tool] | [Sampling] | [Stage]

Rules:
- Apply ALL the fixes listed above
- Keep ALL numeric values and tolerances exactly (after fixing Ø and ± symbols)
- Skip header/footer garbage lines (random letters, form codes, document classification text)
- Output only the clean data rows, one per line

OCR TEXT:
{page_block}

CLEAN OUTPUT:"""

        try:
            response = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": "You are a document parser. Extract and clean inspection table data from OCR text. Output only clean structured rows."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1024,
                temperature=0.0,
                stream=False,
            )
            result = response["choices"][0]["message"]["content"].strip()
            if result:
                cleaned_pages.append(result)
        except Exception:
            # If LLM fails, keep raw OCR for this page
            cleaned_pages.append(page_block)

    return "\n\n".join(cleaned_pages)


def extract_text(file_path: str) -> str:
    """Extract text from any supported file.
    For PDFs: tries pdfplumber first; if fewer than 30 words/page average,
    falls back to OCR → then LLM-assisted cleanup for structured docs.
    """
    ext = Path(file_path).suffix.lower()
    try:
        if ext == ".pdf":
            # ── Step 1: pdfplumber (fast, works on native/digital PDFs) ──
            text = ""
            page_count = 0
            with pdfplumber.open(file_path) as pdf:
                page_count = len(pdf.pages)
                for i, page in enumerate(pdf.pages):
                    t = page.extract_text()
                    if t and t.strip():
                        text += f"\n[Page {i+1}]\n{t}\n"

            word_count = len(text.split())
            avg_words_per_page = word_count / max(page_count, 1)

            # ── Step 2: scanned PDF → OCR ──
            if avg_words_per_page < 30:
                ocr_text = _ocr_pdf(file_path)
                if len(ocr_text.split()) > word_count:
                    # ── Step 3: LLM cleanup of OCR text ──
                    cleaned = _llm_clean_ocr(ocr_text, file_path)
                    return cleaned if cleaned else ocr_text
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
                except Exception:
                    continue

    except Exception as e:
        return f"[Error extracting {file_path}: {e}]"
    return ""


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 60) -> list:
    """Word-based chunking — smaller chunks = better retrieval precision."""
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


def index_file(file_path: str, force: bool = False):
    """Index a single file into the vector store."""
    collection = get_collection()
    rel_path = Path(file_path).name
    fh = file_hash(file_path)

    # Check if already indexed with same hash (skip unless forced)
    indexed = get_indexed_files()
    if not force and rel_path in indexed and indexed[rel_path]["hash"] == fh:
        return 0  # already indexed, unchanged

    # Remove old chunks for this file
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

    # Add to vector store in batches (avoids memory spikes on large files)
    BATCH = 100
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i+BATCH]
        ids = [f"{rel_path}::{j}" for j in range(i, i+len(batch))]
        metas = [{"source": rel_path, "chunk_idx": j} for j in range(i, i+len(batch))]
        collection.add(documents=batch, ids=ids, metadatas=metas)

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


def _normalize_query(query: str) -> list:
    """Generate query variants to handle OCR-mangled part numbers.
    Maruti part numbers like 82610M70F00 get OCR'd as 82610M7OFOO etc.
    """
    import re
    variants = [query]
    q = query.upper().strip()

    # O ↔ 0 substitution (most common OCR error in part numbers)
    o_to_zero = q.replace('O', '0')
    zero_to_o = q.replace('0', 'O')
    if o_to_zero != q:
        variants.append(o_to_zero)
    if zero_to_o != q:
        variants.append(zero_to_o)

    # Both substitutions together (multiple O/0 in same number)
    mixed = q.replace('O', '0').replace('0', 'O')
    if mixed not in variants:
        variants.append(mixed)

    # Strip all non-alphanumeric — match regardless of spaces/hyphens
    bare = re.sub(r'[^A-Z0-9]', '', q)
    bare_o = bare.replace('O', '0')
    bare_z = bare.replace('0', 'O')
    for v in [bare, bare_o, bare_z]:
        if v and v not in variants:
            variants.append(v)

    # Also add with spaces between segments (some OCR adds spaces in numbers)
    spaced = re.sub(r'(\d{4,})([A-Z])', r'\1 \2', q)
    if spaced != q:
        variants.append(spaced)

    return list(dict.fromkeys(variants))  # deduplicate preserving order


def search(query: str, n_results: int = 8) -> list:
    """Search vector store — returns top-N most relevant chunks.
    Tries multiple query variants to handle OCR-mangled part numbers.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    n = min(n_results, collection.count())
    seen_ids = set()
    out = []

    # Try each query variant, merge unique results
    for q_variant in _normalize_query(query):
        results = collection.query(query_texts=[q_variant], n_results=n)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            chunk_id = f"{meta['source']}::{meta.get('chunk_idx', doc[:30])}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                out.append({"text": doc, "source": meta["source"]})
        if len(out) >= n_results:
            break

    return out[:n_results]


# ═══════════════════════════════════════════════════════════════════════════════
# RAG PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def answer_question(question: str) -> dict:
    """Full RAG: search → build context → generate."""
    # Search with query normalization for OCR-mangled part numbers
    results = search(question, n_results=8)

    # If no results and query looks like a part number, try searching
    # by just the numeric prefix (first 5 digits)
    if not results:
        import re
        part_nums = re.findall(r'\b\d{5}[A-Z0-9]{3,}\b', question.upper())
        for pn in part_nums:
            prefix = pn[:5]  # e.g. "82610" from "82610M70F00"
            results = search(prefix, n_results=8)
            if results:
                break

    context = ""
    sources = []
    if results:
        context_parts = []
        for r in results:
            context_parts.append(f"[Source: {r['source']}]\n{r['text']}")
            if r["source"] not in sources:
                sources.append(r["source"])
        context = "\n\n---\n\n".join(context_parts)

    memory_context = ""
    recent = get_recent_conversations(2)
    if recent:
        memory_parts = [f"User: {u}\nAssistant: {a[:150]}" for u, a in recent]
        memory_context = "Recent conversation:\n" + "\n".join(memory_parts) + "\n\n"

    if context:
        prompt = f"""{memory_context}The following is extracted content from Maruti Inspection Standard (MIS) documents.
These are scanned PDFs — minor OCR errors may exist (character substitutions, symbol misreads).
Document structure: S.No | Inspection Item | Criteria | Method | Tool | Sampling Plan | Stage

{context}

---
Based ONLY on the document content above, answer this question as specifically and completely as possible:
{question}

Include exact values, numbers, tolerances, part numbers, and specifications. Cite the source document name."""
    else:
        prompt = f"""{memory_context}Question: {question}

No relevant documents found in the knowledge base. Please upload relevant documents first."""

    response = llm_generate(prompt, max_tokens=768)
    save_conversation(question, response, sources)
    return {"response": response, "sources": sources}


# ═══════════════════════════════════════════════════════════════════════════════
# PDF EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def export_chat_pdf(messages) -> bytes:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Maruti AI Copilot - Chat Export", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(0, 5, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.ln(5)

    for msg in messages:
        if msg["role"] == "user":
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(0, 0, 128)
            pdf.cell(0, 5, "USER:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(0, 100, 0)
            pdf.cell(0, 5, "ASSISTANT:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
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
        upload_key = tuple(sorted(f.name for f in uploaded))
        if st.session_state.get("last_upload_key") != upload_key:
            st.session_state["last_upload_key"] = upload_key
            results_log = []
            total_chunks = 0

            for f in uploaded:
                if f.name.lower() in ("readme.txt", "readme.md", ".gitkeep"):
                    continue
                try:
                    save_path = DOCS_DIR / f.name
                    save_path.write_bytes(f.getbuffer())
                    n = index_file(str(save_path), force=True)
                    if n == 0:
                        results_log.append((f.name, 0, "❌ no text extracted — file may be corrupt or empty"))
                    else:
                        results_log.append((f.name, n, None))
                    total_chunks += n
                except Exception as e:
                    results_log.append((f.name, 0, f"❌ error: {e}"))

            ok = [r for r in results_log if r[2] is None]
            fail = [r for r in results_log if r[2]]

            if ok:
                st.success(f"✓ Indexed {len(ok)} file(s) — {total_chunks} chunks")
            for name, n, msg in results_log:
                if msg is None:
                    st.sidebar.caption(f"✅ {name}: {n} chunks")
                else:
                    st.sidebar.error(f"{name}: {msg}")
            st.rerun()

    if st.button("🔄 Sync All", use_container_width=True):
        with st.spinner("Syncing..."):
            n = sync_all_documents()
        st.success(f"✓ {n} new chunks")

    if st.button("♻️ Re-index All (force)", use_container_width=True):
        with st.spinner("Clearing old index and re-indexing all documents..."):
            col = get_collection()
            all_ids = col.get()["ids"]
            if all_ids:
                col.delete(ids=all_ids)
            conn = sqlite3.connect(str(DB_PATH))
            conn.execute("DELETE FROM file_index")
            conn.commit()
            conn.close()
            n = sync_all_documents()
        st.success(f"✓ Re-indexed {n} chunks fresh")

    # Stats — exclude app placeholder files
    collection = get_collection()
    indexed = get_indexed_files()
    real_files = {k: v for k, v in indexed.items() if k.lower() not in ("readme.txt", "readme.md", ".gitkeep")}
    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Files", len(real_files))
    c2.metric("Chunks", collection.count())
    st.metric("Memory", f"{get_conversation_count()} conversations")

    st.divider()
    st.markdown("### Indexed")
    for fname in sorted(real_files.keys()):
        ext = Path(fname).suffix.lower()
        icon = {"pdf": "📕", "docx": "📘", "xlsx": "📗", "pptx": "📙", "csv": "📊"}.get(ext.lstrip("."), "📄")
        chunks = real_files[fname]["chunks"]
        st.text(f"{icon} {fname}  ({chunks})")

    st.divider()
    if MODEL_PATH:
        st.caption(f"🤖 {Path(MODEL_PATH).stem}")
    else:
        st.error("No .gguf model in models/")
    st.caption(f"📂 {DOCS_DIR}")

# ─── Main Tabs ────────────────────────────────────────────────────────────────

tab_home, tab_chat, tab_compare, tab_video, tab_summarize, tab_sop, tab_report, tab_sap, tab_search, tab_debug = st.tabs(["🏠 Home", "💬 Chat", "📊 Excel ↔ PDF", "🎥 Video", "📝 Summarize", "📋 SOP Gen", "📑 Reports", "🏭 SAP Guide", "🔍 Search", "🔬 Diagnostics"])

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
    real_indexed = {k: v for k, v in indexed.items() if k.lower() not in ("readme.txt", "readme.md", ".gitkeep")}
    with col1:
        st.metric("📁 Documents", len(real_indexed))
    with col2:
        st.metric("🧩 Knowledge Chunks", collection.count())
    with col3:
        st.metric("💾 Conversations", get_conversation_count())
    with col4:
        st.metric("🤖 Model", Path(MODEL_PATH).stem[:15] if MODEL_PATH else "None")

    st.divider()

    # ── AI Pipeline Visualization ─────────────────────────────────────────
    st.markdown("### 🔬 AI Processing Pipeline")
    st.caption("How your documents get from scan to answer")

    st.markdown("""
    <style>
    .pipeline-box {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 100%);
        border-radius: 12px; padding: 1.2rem; color: white;
        text-align: center; margin: 0.3rem;
        box-shadow: 0 4px 15px rgba(13,71,161,0.3);
    }
    .pipeline-box h4 { margin: 0 0 0.4rem 0; font-size: 0.95rem; color: #fff; }
    .pipeline-box p { margin: 0; font-size: 0.75rem; color: #bbdefb; line-height: 1.4; }
    .pipeline-arrow { text-align: center; font-size: 1.5rem; color: #1565c0;
                      display: flex; align-items: center; justify-content: center; }
    .pipeline-step-num { background: #e3f2fd; color: #1a237e; border-radius: 50%;
                         width: 24px; height: 24px; display: inline-flex;
                         align-items: center; justify-content: center;
                         font-size: 0.75rem; font-weight: bold; margin-bottom: 0.4rem; }
    .stage-label { font-size: 0.65rem; color: #90caf9; text-transform: uppercase;
                   letter-spacing: 1px; margin-bottom: 0.2rem; }
    </style>
    """, unsafe_allow_html=True)

    # Row 1: Document Ingestion Pipeline
    st.markdown("#### 📄 Document Ingestion Pipeline")
    cols = st.columns([3, 1, 3, 1, 3, 1, 3, 1, 3])

    with cols[0]:
        st.markdown("""<div class="pipeline-box">
        <div class="stage-label">Input</div>
        <h4>📄 Scanned PDF</h4>
        <p>MIS / SMIR / GSIS-P<br>Bad quality scans<br>Industrial documents</p>
        </div>""", unsafe_allow_html=True)

    with cols[1]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols[2]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #4a148c, #6a1b9a);">
        <div class="stage-label">Vision OCR</div>
        <h4>👁️ Surya OCR</h4>
        <p>AI-powered detection<br>300 DPI rendering<br>PyMuPDF page render</p>
        </div>""", unsafe_allow_html=True)

    with cols[3]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols[4]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #1b5e20, #2e7d32);">
        <div class="stage-label">LLM Cleanup</div>
        <h4>🧠 LLM Correction</h4>
        <p>Qwen2.5-7B fixes OCR<br>Reconstructs table rows<br>Zero hallucination mode</p>
        </div>""", unsafe_allow_html=True)

    with cols[5]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols[6]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #e65100, #bf360c);">
        <div class="stage-label">Embeddings</div>
        <h4>🔢 Vector Index</h4>
        <p>all-MiniLM-L6-v2<br>ChromaDB storage<br>Cosine similarity</p>
        </div>""", unsafe_allow_html=True)

    with cols[7]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols[8]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #37474f, #263238);">
        <div class="stage-label">Storage</div>
        <h4>💾 SQLite + Chroma</h4>
        <p>Persistent memory<br>Conversation history<br>File index tracking</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 2: Query Pipeline
    st.markdown("#### 💬 Query & Answer Pipeline")
    cols2 = st.columns([3, 1, 3, 1, 3, 1, 3, 1, 3])

    with cols2[0]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #37474f, #263238);">
        <div class="stage-label">Input</div>
        <h4>❓ User Question</h4>
        <p>Natural language query<br>e.g. "What is striker<br>height tolerance?"</p>
        </div>""", unsafe_allow_html=True)

    with cols2[1]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols2[2]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #e65100, #bf360c);">
        <div class="stage-label">Retrieval</div>
        <h4>🔍 Semantic Search</h4>
        <p>Query embedded<br>Top-8 chunks retrieved<br>Cosine similarity match</p>
        </div>""", unsafe_allow_html=True)

    with cols2[3]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols2[4]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #1b5e20, #2e7d32);">
        <div class="stage-label">Context Build</div>
        <h4>📋 RAG Context</h4>
        <p>Retrieved chunks merged<br>Memory context added<br>Structured prompt built</p>
        </div>""", unsafe_allow_html=True)

    with cols2[5]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols2[6]:
        st.markdown("""<div class="pipeline-box" style="background: linear-gradient(135deg, #4a148c, #6a1b9a);">
        <div class="stage-label">Generation</div>
        <h4>🤖 Qwen2.5-7B</h4>
        <p>Local LLM inference<br>GPU accelerated<br>32K context window</p>
        </div>""", unsafe_allow_html=True)

    with cols2[7]:
        st.markdown('<div class="pipeline-arrow">→</div>', unsafe_allow_html=True)

    with cols2[8]:
        st.markdown("""<div class="pipeline-box">
        <div class="stage-label">Output</div>
        <h4>✅ Accurate Answer</h4>
        <p>Cited from source docs<br>Exact specs & values<br>Saved to memory</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tech stack badges
    st.markdown("#### ⚙️ Technology Stack")
    tech_cols = st.columns(6)
    techs = [
        ("🦙", "Qwen2.5-7B", "Local LLM"),
        ("👁️", "Surya OCR", "Document Reading"),
        ("🔢", "MiniLM-L6", "Embeddings"),
        ("🗄️", "ChromaDB", "Vector Store"),
        ("💾", "SQLite", "Memory"),
        ("🔒", "100% Local", "No Cloud"),
    ]
    for col, (icon, name, desc) in zip(tech_cols, techs):
        col.markdown(f"""<div style="background:#f0f4ff; border:1px solid #c5cae9; border-radius:8px;
        padding:0.6rem; text-align:center; margin:0.2rem;">
        <div style="font-size:1.4rem">{icon}</div>
        <div style="font-weight:600; font-size:0.8rem; color:#1a237e">{name}</div>
        <div style="font-size:0.65rem; color:#666">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # ── Platform Capabilities ─────────────────────────────────────────────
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
    - **Enterprise Ready** — Runs on standard Windows workstations (32GB RAM + GPU)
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
                # Image: OCR with EasyOCR
                try:
                    import easyocr
                    import numpy as np
                    from PIL import Image
                    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                    img_arr = np.array(Image.open(str(tmp_path)).convert("RGB"))
                    results = reader.readtext(img_arr, detail=0, paragraph=True)
                    img_text = " ".join(results)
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
            results = search(prompt, n_results=8)

            # Fallback: if no results and query has a part number, search by prefix
            if not results:
                import re as _re
                part_nums = _re.findall(r'\b\d{5}[A-Z0-9]{3,}\b', prompt.upper())
                for pn in part_nums:
                    results = search(pn[:5], n_results=8)
                    if results:
                        break
            context = ""
            sources = []
            if results:
                context_parts = []
                for r in results:
                    context_parts.append(f"[Source: {r['source']}]\n{r['text']}")
                    if r["source"] not in sources:
                        sources.append(r["source"])
                context = "\n\n---\n\n".join(context_parts)

            # Add file context
            if file_context:
                context = file_context + "\n\n---\n\n" + context if context else file_context

            memory_context = ""
            recent = get_recent_conversations(2)
            if recent:
                memory_parts = [f"User: {u}\nAssistant: {a[:120]}" for u, a in recent]
                memory_context = "Recent conversation:\n" + "\n".join(memory_parts) + "\n\n"

            if context:
                full_prompt = f"""{memory_context}The following is extracted content from Maruti Inspection Standard (MIS) documents.
These are scanned PDFs — minor OCR errors may exist (character substitutions, symbol misreads).
Document structure: S.No | Inspection Item | Criteria | Method | Tool | Sampling Plan | Stage

{context}

---
Based ONLY on the document content above, answer this question as specifically and completely as possible:
{prompt}

Include exact values, numbers, tolerances, part numbers, and specifications. Cite the source document name."""
            else:
                full_prompt = f"""{memory_context}Question: {prompt}

No documents found in the knowledge base. Please upload relevant PDFs or documents first."""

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

# ── Reconciliation helpers (Excel ↔ PDF) ────────────────────────────────────

def _rec_safe_float(x):
    """Best-effort float parse; returns None on failure."""
    try:
        return float(str(x).strip())
    except Exception:
        return None


def _rec_decimals(num_str: str) -> int:
    """Count decimal places in a numeric string ('0.25' -> 2)."""
    s = str(num_str).strip()
    return len(s.split(".")[-1]) if "." in s else 0


def _rec_is_asym(spec: str) -> bool:
    """True only for a genuine asymmetric tolerance ('+a/-b', '+a -b', '-b/+a').

    Detects a '+num' and a '-num' acting as paired tolerances. Does NOT trip on
    a slash that belongs to a unit (e.g. 'g/cm3', 'N/mm2').
    """
    s = str(spec).replace("−", "-")
    return bool(re.search(r'\+\s*\d[\d.]*\s*/?\s*-\s*\d', s)
                or re.search(r'-\s*\d[\d.]*\s*/?\s*\+\s*\d', s))


def _rec_to_pm(spec: str) -> str:
    """Convert a symmetric 'X+Y' dimension spec to 'X±Y'.
    Asymmetric specs ('X +a/-b') are left untouched.
    """
    s = str(spec)
    if _rec_is_asym(s):  # asymmetric -> leave
        return s
    return re.sub(r'(\d)\s*\+\s*(\d)', r'\1±\2', s, count=1)


def parse_dimension_spec(spec: str):
    """Parse a MIS dimension/tolerance spec into target + limits.

    Handles:
      • symmetric:   '7.3±0.25', '7.3 ± 0.25', '7.3+0.25'  -> lower/upper = 7.05 / 7.55
      • asymmetric:  '8 +0.2/-0.1', '8 +0.2 -0.1'          -> lower/upper = 7.9  / 8.2
      • plain value: '7.3'                                  -> no limits

    Returns dict {target, lower, upper, decimals} or None if no numeric target.
    lower/upper are None when the spec carries no tolerance.
    """
    if spec is None:
        return None
    s = str(spec).strip().replace("−", "-")
    if not s:
        return None

    m = re.match(r'\s*[ØøΦφ]?\s*(-?\d+(?:\.\d+)?)', s)  # leading numeric target
    if not m:
        return None
    target = float(m.group(1))
    rest = s[m.end():]
    decimals = _rec_decimals(m.group(1))
    lower = upper = None

    a1 = re.search(r'\+\s*(\d+(?:\.\d+)?)\s*/?\s*-\s*(\d+(?:\.\d+)?)', rest)   # +a/-b
    a2 = re.search(r'-\s*(\d+(?:\.\d+)?)\s*/?\s*\+\s*(\d+(?:\.\d+)?)', rest)   # -b/+a
    sym = re.search(r'[±+]\s*(\d+(?:\.\d+)?)', rest)                          # ±t or +t

    if a1:
        up, lo = float(a1.group(1)), float(a1.group(2))
        upper, lower = round(target + up, 6), round(target - lo, 6)
        decimals = max(decimals, _rec_decimals(a1.group(1)), _rec_decimals(a1.group(2)))
    elif a2:
        lo, up = float(a2.group(1)), float(a2.group(2))
        upper, lower = round(target + up, 6), round(target - lo, 6)
        decimals = max(decimals, _rec_decimals(a2.group(1)), _rec_decimals(a2.group(2)))
    elif sym:
        tol = float(sym.group(1))
        lower, upper = round(target - tol, 6), round(target + tol, 6)
        decimals = max(decimals, _rec_decimals(sym.group(1)))

    return {"target": target, "lower": lower, "upper": upper, "decimals": decimals}


def _rec_fmt(val, decimals):
    """Format a numeric limit to the spec's decimal places."""
    if val is None:
        return ""
    try:
        d = int(decimals) if decimals not in (None, "") else 2
    except Exception:
        d = 2
    return f"{float(val):.{d}f}"


def _rec_find_columns(df):
    """Map logical roles to actual Excel column objects (most-specific first)."""
    roles = {}
    for c in df.columns:
        cl = str(c).lower().strip()
        if "mic" in cl and "mic" not in roles:
            roles["mic"] = c
        elif "inspection item" in cl and "item" not in roles:
            roles["item"] = c
        elif "parameter" in cl and "param" not in roles:
            roles["param"] = c
        elif "lower" in cl and "lower" not in roles:
            roles["lower"] = c
        elif "upper" in cl and "upper" not in roles:
            roles["upper"] = c
        elif "target" in cl and "target" not in roles:
            roles["target"] = c
        elif "decimal" in cl and "decimal" not in roles:
            roles["decimal"] = c
    # Serial / operation-number column
    for c in df.columns:
        raw = str(c).lower().strip()
        cl = raw.replace(" ", "").replace(".", "").replace("_", "")
        if "operation" in raw or "serial" in raw \
                or cl in ("sno", "srno", "opno", "operationno", "operationnumber", "sl", "slno", "no", "srno") \
                or cl.startswith("sno") or cl.startswith("opno") or cl.startswith("srno"):
            roles["serial"] = c
            break
    # Fallbacks
    if "item" not in roles:
        for c in df.columns:
            if "item" in str(c).lower():
                roles["item"] = c
                break
    if "param" not in roles:
        for c in df.columns:
            cl = str(c).lower()
            if "spec" in cl or "criteria" in cl or "dimension" in cl:
                roles["param"] = c
                break
    return roles


def _rec_find_header_row(ws, df_columns, max_scan=15):
    """Locate the header row in the worksheet by matching df column names."""
    target = set(str(c).strip() for c in df_columns if str(c).strip())
    best_row, best_hits = 1, 0
    for r in range(1, min(ws.max_row, max_scan) + 1):
        vals = set(str(c.value).strip() for c in ws[r] if c.value is not None)
        hits = len(target & vals)
        if hits > best_hits:
            best_hits, best_row = hits, r
    return best_row


def _pdf_text_for_compare(path, use_llm=False):
    """PDF extraction for reconciliation (Bug 3 pipeline).

    1. pdfplumber native text.
    2. avg > 30 words/page  -> use native text directly (digital PDF, instant).
    3. avg < 30 words/page  -> Surya OCR via _ocr_pdf (200 DPI, fast).
    4. use_llm=True only    -> _llm_clean_ocr reconstructs structured rows
                               (runs the 7B model per page — slow; opt-in).

    The compare tab shows the PDF image to the human, so raw OCR text is enough
    for reference by default; the expensive LLM cleanup is opt-in.

    Returns (text, method_label, avg_words_per_page).
    """
    native, pages = "", 0
    try:
        with pdfplumber.open(path) as pdf:
            pages = len(pdf.pages)
            for i, page in enumerate(pdf.pages):
                t = page.extract_text()
                if t and t.strip():
                    native += f"\n[Page {i+1}]\n{t}\n"
    except Exception as e:
        return f"[PDF read error: {e}]", "error", 0.0

    avg = len(native.split()) / max(pages, 1)
    if avg >= 30:
        return native, "pdfplumber (native text)", avg

    # Scanned -> OCR at 200 DPI (fast). LLM cleanup only if explicitly requested.
    ocr = _ocr_pdf(path, dpi=200)
    if use_llm and ocr and not ocr.startswith("[OCR"):
        cleaned = _llm_clean_ocr(ocr, path)
        text = cleaned if cleaned.strip() else ocr
        return text, "Surya OCR + LLM cleanup", avg
    return ocr, "Surya OCR (fast)", avg


def _render_pdf_pngs(pdf_bytes, dpi=150):
    """Render each PDF page to PNG bytes for reliable in-app display.

    A base64 <iframe src="data:application/pdf"> is blocked by modern browsers,
    so we rasterise pages with PyMuPDF and show them via st.image instead.
    """
    import fitz  # PyMuPDF
    out = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), colorspace=fitz.csRGB)
            out.append(pix.tobytes("png"))
        doc.close()
    except Exception:
        pass
    return out


with tab_compare:
    import io
    from openpyxl import load_workbook

    st.markdown("### Excel ↔ PDF Reconciliation (Human-in-the-Loop)")
    st.caption("Flags OCR errors in the Excel, auto-computes tolerance limits, renumbers operations, "
               "and preserves every other column on download.")

    col_pdf, col_excel = st.columns(2)
    with col_pdf:
        pdf_file = st.file_uploader("Upload PDF (source of truth)", type=["pdf"], key="compare_pdf")
    with col_excel:
        excel_file = st.file_uploader("Upload Excel (to correct)", type=["xlsx", "xls"], key="compare_excel")

    if pdf_file and excel_file:
        pdf_bytes = pdf_file.getvalue()
        excel_bytes = excel_file.getvalue()

        deep_ocr = st.checkbox(
            "Deep LLM cleanup of scanned PDF (slower — runs the 7B model per page)",
            value=False, key="cmp_deep_ocr",
            help="Only affects scanned PDFs. Digital PDFs always use fast native text. "
                 "Leave off unless the raw OCR text looks too garbled to reference.")

        # ── Extract PDF text once, cached across Streamlit reruns ───────────────
        pdf_key = "cmp_pdf_" + hashlib.md5(pdf_bytes).hexdigest() + ("_llm" if deep_ocr else "")
        if pdf_key not in st.session_state:
            tmp_pdf = DOCS_DIR / ("_cmp_" + pdf_file.name)
            tmp_pdf.write_bytes(pdf_bytes)
            spin = "Reading PDF (native text; OCR + LLM cleanup for scanned)..." if deep_ocr \
                else "Reading PDF (native text; fast OCR for scanned)..."
            with st.spinner(spin):
                p_text, p_method, p_avg = _pdf_text_for_compare(str(tmp_pdf), use_llm=deep_ocr)
            st.session_state[pdf_key] = {"text": p_text, "method": p_method, "avg": p_avg}
            try:
                tmp_pdf.unlink()
            except Exception:
                pass
        pdf_info = st.session_state[pdf_key]
        pdf_text = pdf_info["text"]

        # ── Render PDF page images once (independent of the OCR toggle) ─────────
        img_key = "cmp_img_" + hashlib.md5(pdf_bytes).hexdigest()
        if img_key not in st.session_state:
            with st.spinner("Rendering PDF pages..."):
                st.session_state[img_key] = _render_pdf_pngs(pdf_bytes)
        page_pngs = st.session_state[img_key]

        # ── Load the Excel ─────────────────────────────────────────────────────
        try:
            df_excel = pd.read_excel(io.BytesIO(excel_bytes))
        except Exception as e:
            st.error(f"Could not read the Excel file: {e}")
            df_excel = None

        # ── Column mapping (full width, above the split) ────────────────────────
        roles = {}
        param_col = None
        if df_excel is not None and len(df_excel.columns):
            col_lookup = {str(c): c for c in df_excel.columns}
            roles = _rec_find_columns(df_excel)

            excel_key = hashlib.md5(excel_bytes).hexdigest()
            if st.session_state.get("rec_excel_key") != excel_key:
                st.session_state.rec_excel_key = excel_key
                st.session_state.rec_corrections = {}
            st.session_state.setdefault("rec_corrections", {})

            with st.expander("⚙️ Column mapping — auto-detected, override if wrong"):
                opts = ["(none)"] + list(col_lookup.keys())

                def _sel(role, label):
                    cur = str(roles.get(role)) if roles.get(role) is not None else "(none)"
                    idx = opts.index(cur) if cur in opts else 0
                    choice = st.selectbox(label, opts, index=idx, key=f"rec_map_{role}")
                    roles[role] = None if choice == "(none)" else col_lookup[choice]

                mc1, mc2 = st.columns(2)
                with mc1:
                    _sel("serial", "Operation / S.No column")
                    _sel("mic", "MIC column")
                    _sel("item", "Inspection Item column")
                    _sel("param", "Parameter / Spec column")
                with mc2:
                    _sel("target", "Target column")
                    _sel("lower", "Lower Limit column")
                    _sel("upper", "Upper Limit column")
                    _sel("decimal", "Decimal Places column")

            param_col = roles.get("param")

        # ── Side-by-side: PDF (always) | Excel review ──────────────────────────
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("#### PDF (source of truth)")
            st.caption(f"Extraction: **{pdf_info['method']}**  ·  {pdf_info['avg']:.0f} words/page  ·  "
                       f"{len(page_pngs)} page(s)")
            if page_pngs:
                if len(page_pngs) > 1:
                    pno = st.number_input("Page", min_value=1, max_value=len(page_pngs),
                                          value=1, step=1, key="cmp_pdf_page")
                else:
                    pno = 1
                st.image(page_pngs[int(pno) - 1], use_container_width=True)
            else:
                st.warning("Could not render this PDF for preview.")
            with st.expander("📄 Extracted PDF text (what the system read)"):
                st.text_area("pdf_text", pdf_text[:20000], height=300, label_visibility="collapsed")

        with col_right:
            st.markdown("#### Excel — Review & Correct")

            if df_excel is None or not len(df_excel.columns):
                st.error("Could not read the Excel file.")
            elif not param_col:
                st.error("Could not identify the Parameter/Spec column. Set it in **Column mapping** above.")
            else:
                mic_col = roles.get("mic")
                item_col = roles.get("item")

                # ── Scan for suspicious cells ──────────────────────────────────
                suspicious = []
                for idx in range(len(df_excel)):
                    param_raw = df_excel.at[idx, param_col]
                    param = "" if pd.isna(param_raw) else str(param_raw).strip()
                    if param.lower() in ("", "nan", "none"):
                        continue
                    mic = str(df_excel.at[idx, mic_col]).strip().upper() if mic_col else ""
                    item = str(df_excel.at[idx, item_col]).strip() if item_col else ""

                    is_dim = "DIMENSION" in mic
                    has_plus_tol = bool(re.search(r'\d(?:\.\d+)?\s*\+\s*\d', param)) \
                        and not _rec_is_asym(param)
                    tol_row = is_dim or has_plus_tol

                    reasons = []
                    suggested = param

                    if tol_row and has_plus_tol and "±" not in suggested:
                        suggested = _rec_to_pm(suggested)
                        reasons.append("'+' → '±' (tolerance)")

                    if "¥" in suggested:
                        suggested = suggested.replace("¥", "-")
                        reasons.append("'¥' → '-'")
                    if ":selected:" in suggested or ":unselected:" in suggested:
                        suggested = suggested.replace(":selected:", "").replace(":unselected:", "").strip()
                        reasons.append("removed :selected: artifact")
                    if any(ch in suggested for ch in ("Â", "Ã", "â")):
                        reasons.append("encoding artifact")

                    spec = parse_dimension_spec(suggested) if tol_row else None
                    if spec and spec["lower"] is not None and not reasons:
                        reasons.append("verify tolerance & auto-fill limits")

                    if reasons:
                        suspicious.append({
                            "idx": idx, "row_num": idx + 1, "mic": mic, "item": item,
                            "current": param, "suggested": suggested, "reasons": reasons, "spec": spec,
                        })

                st.caption(f"{len(suspicious)} cell(s) flagged out of {len(df_excel)} rows")

                if st.button("↻ Recompute all limits from current values", key="rec_recompute"):
                    for s in suspicious:
                        for p in ("lo", "tg", "up", "dc"):
                            st.session_state.pop(f"rec_{p}_{s['idx']}", None)
                    st.rerun()

                if not suspicious:
                    st.success("No suspicious cells found — every row looks clean.")

                for s in suspicious:
                    label = f"Row {s['row_num']} · {s['item'][:32]}" + (f" [{s['mic'][:10]}]" if s['mic'] else "")
                    with st.expander(label, expanded=False):
                        st.markdown(f"**Current:** `{s['current']}`")
                        st.markdown("**Issues:** " + ", ".join(s["reasons"]))
                        corrected = st.text_input("Corrected value", value=s["suggested"],
                                                  key=f"rec_fix_{s['idx']}")

                        entry = {"param": corrected, "target": None, "lower": None,
                                 "upper": None, "decimals": None}

                        live_spec = parse_dimension_spec(corrected) if s["spec"] is not None else None
                        if live_spec and live_spec["lower"] is not None:
                            d = live_spec["decimals"]
                            lc1, lc2, lc3, lc4 = st.columns(4)
                            with lc1:
                                entry["lower"] = st.text_input("Lower", value=_rec_fmt(live_spec["lower"], d),
                                                               key=f"rec_lo_{s['idx']}")
                            with lc2:
                                entry["target"] = st.text_input("Target", value=_rec_fmt(live_spec["target"], d),
                                                                key=f"rec_tg_{s['idx']}")
                            with lc3:
                                entry["upper"] = st.text_input("Upper", value=_rec_fmt(live_spec["upper"], d),
                                                               key=f"rec_up_{s['idx']}")
                            with lc4:
                                entry["decimals"] = st.text_input("Dec.", value=str(d),
                                                                  key=f"rec_dc_{s['idx']}")
                            st.caption(f"Lower = target − tol · Upper = target + tol  →  "
                                       f"{_rec_fmt(live_spec['lower'], d)} / {_rec_fmt(live_spec['upper'], d)}")

                        st.session_state.rec_corrections[s["idx"]] = entry

        # ── Full Excel (all rows) + apply/download — only when ready ────────────
        if df_excel is not None and param_col:
            st.markdown("---")
            st.markdown(f"#### Full Excel — all {len(df_excel)} rows")
            st.dataframe(df_excel, use_container_width=True, height=360)

            serial_col = roles.get("serial")
            renumber = st.checkbox("Renumber operation / S.No column sequentially (1…n)",
                                   value=True, disabled=serial_col is None)
            if serial_col is None:
                st.caption("No S.No / Op.No column detected — set it in **Column mapping** to enable renumbering.")

            if st.button("✅ Apply corrections & build corrected Excel",
                         type="primary", use_container_width=True):
                try:
                    wb = load_workbook(io.BytesIO(excel_bytes))
                except Exception as e:
                    st.error(f"openpyxl could not open this workbook (save as .xlsx?): {e}")
                    wb = None

                if wb is not None:
                    ws = wb.active
                    header_row = _rec_find_header_row(ws, df_excel.columns)

                    # Normalised header lookup so whitespace/case differences between the
                    # pandas column name and the worksheet cell can't silently break mapping.
                    def _norm(x):
                        return re.sub(r"\s+", " ", str(x).strip().lower())

                    col_idx = {}
                    for cell in ws[header_row]:
                        if cell.value is not None:
                            col_idx[_norm(cell.value)] = cell.column

                    def _cidx(role):
                        name = roles.get(role)
                        return col_idx.get(_norm(name)) if name is not None else None

                    pcol = _cidx("param"); tcol = _cidx("target"); lcol = _cidx("lower")
                    ucol = _cidx("upper"); dcol = _cidx("decimal"); scol = _cidx("serial")

                    applied, limit_rows = 0, 0
                    for idx, entry in st.session_state.rec_corrections.items():
                        xl_row = header_row + 1 + idx
                        new_param = entry.get("param")

                        if pcol and new_param is not None \
                                and new_param != str(df_excel.at[idx, roles["param"]]):
                            ws.cell(row=xl_row, column=pcol, value=new_param)
                            applied += 1

                        spec = parse_dimension_spec(new_param)
                        if spec and spec["lower"] is not None:
                            dv = _rec_safe_float(entry.get("decimals"))
                            dv = int(dv) if dv is not None else spec["decimals"]

                            def _pick(field_val, auto_val):
                                fv = _rec_safe_float(field_val)
                                return fv if fv is not None else auto_val

                            tv = _pick(entry.get("target"), spec["target"])
                            lv = _pick(entry.get("lower"), spec["lower"])
                            uv = _pick(entry.get("upper"), spec["upper"])

                            if tcol and tv is not None:
                                ws.cell(row=xl_row, column=tcol, value=round(tv, dv))
                            if lcol and lv is not None:
                                ws.cell(row=xl_row, column=lcol, value=round(lv, dv))
                            if ucol and uv is not None:
                                ws.cell(row=xl_row, column=ucol, value=round(uv, dv))
                            if dcol:
                                ws.cell(row=xl_row, column=dcol, value=dv)
                            limit_rows += 1

                    renum_count = 0
                    if renumber and scol:
                        counter = 1
                        pcheck = roles.get("param"); icheck = roles.get("item")
                        for idx in range(len(df_excel)):
                            pv = df_excel.at[idx, pcheck] if pcheck else None
                            iv = df_excel.at[idx, icheck] if icheck else None
                            has_content = (pv is not None and str(pv).strip().lower() not in ("", "nan", "none")) \
                                or (iv is not None and str(iv).strip().lower() not in ("", "nan", "none"))
                            if has_content:
                                ws.cell(row=header_row + 1 + idx, column=scol, value=counter)
                                counter += 1
                                renum_count += 1

                    out = io.BytesIO()
                    wb.save(out)

                    msg = f"Applied {applied} value correction(s) · filled limits on {limit_rows} row(s)"
                    if renumber and scol:
                        msg += f" · renumbered {renum_count} operations"
                    msg += ". All other columns preserved."
                    st.success(msg)

                    st.download_button(
                        "📥 Download corrected Excel",
                        out.getvalue(),
                        f"corrected_{excel_file.name}",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )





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

                import easyocr
                import numpy as np
                ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                frame_texts = []

                progress = st.progress(0)
                for i in range(n_frames):
                    t = i * sample_interval
                    frame = clip.get_frame(t)
                    results = ocr_reader.readtext(frame, detail=0, paragraph=True)
                    frame_text = " ".join(results)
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
                    ocr_text = _ocr_pdf(str(tmp_path))
                    if ocr_text.strip() and not ocr_text.startswith("[OCR"):
                        text = ocr_text
                        st.info("📷 Scanned PDF detected — used OCR to extract text")
                    else:
                        st.warning(f"OCR result: {ocr_text[:200]}")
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
                from fpdf.enums import XPos, YPos
                pdf = FPDF()
                pdf.set_auto_page_break(auto=True, margin=15)
                pdf.add_page()
                
                # Header
                pdf.set_font("Helvetica", "B", 16)
                pdf.set_text_color(26, 35, 126)
                title_text = f"{summary_type}"
                pdf.cell(0, 10, title_text, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
                pdf.set_font("Helvetica", "", 10)
                pdf.set_text_color(100, 100, 100)
                doc_name = sum_file.name.encode("latin-1", "replace").decode("latin-1")
                pdf.cell(0, 6, f"Document: {doc_name}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
                pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Maruti AI Copilot", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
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
                        except Exception:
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
                        except Exception:
                            for chunk in [safe[i:i+80] for i in range(0, len(safe), 80)]:
                                pdf.multi_cell(0, 5, chunk)
                
                # Footer
                pdf.ln(10)
                pdf.set_draw_color(200, 200, 200)
                pdf.line(10, pdf.get_y(), 200, pdf.get_y())
                pdf.ln(5)
                pdf.set_font("Helvetica", "I", 7)
                pdf.set_text_color(150, 150, 150)
                pdf.cell(0, 4, "Internal Use Only - Maruti Suzuki India Ltd. - Quality Management Department", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
                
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
            from fpdf.enums import XPos, YPos
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, sop_title or "Standard Operating Procedure", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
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
            from fpdf.enums import XPos, YPos
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(0, 10, report_title, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
            pdf.set_font("Helvetica", "", 8)
            pdf.cell(0, 5, f"Date: {datetime.now().strftime('%Y-%m-%d')} | Generated by Maruti AI Copilot", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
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

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 9: DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════════

with tab_debug:
    st.markdown("### 🔬 Diagnostics — Debug PDF Extraction & Retrieval")
    st.caption("Use this to verify what text was extracted from your PDFs and what the retriever actually returns.")

    diag_tab1, diag_tab2, diag_tab3 = st.tabs(["📄 Test Extraction", "🗂️ View Indexed Chunks", "🔍 Test Retrieval"])

    # ── TAB A: Test extraction on any file ────────────────────────────────────
    with diag_tab1:
        st.markdown("#### Upload a PDF and see exactly what text is extracted")
        test_pdf = st.file_uploader("Upload PDF to test", type=["pdf"], key="diag_pdf")

        if test_pdf:
            import io as _io
            tmp = DOCS_DIR / ("_diag_" + test_pdf.name)
            tmp.write_bytes(test_pdf.getbuffer())

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Method 1: pdfplumber (native text)**")
                pdfplumber_text = ""
                page_count = 0
                try:
                    with pdfplumber.open(str(tmp)) as pdf:
                        page_count = len(pdf.pages)
                        for i, page in enumerate(pdf.pages):
                            t = page.extract_text()
                            if t and t.strip():
                                pdfplumber_text += f"[Page {i+1}]\n{t}\n\n"
                    word_count = len(pdfplumber_text.split())
                    avg = word_count / max(page_count, 1)
                    st.metric("Pages", page_count)
                    st.metric("Words extracted", word_count)
                    st.metric("Avg words/page", f"{avg:.0f}")
                    if avg < 30:
                        st.error("⚠️ LOW — scanned PDF, OCR will be triggered")
                    else:
                        st.success("✅ GOOD — native text PDF, no OCR needed")
                    # Show full text with scrollable area
                    st.text_area("Full pdfplumber text", pdfplumber_text, height=400)
                except Exception as e:
                    st.error(f"pdfplumber error: {e}")

            with col2:
                st.markdown("**Method 2: Surya OCR (AI-powered, best for bad scans)**")
                if st.button("Run OCR on this PDF", key="run_ocr_diag"):
                    with st.spinner("Running OCR — 10-30s per page..."):
                        ocr_text = _ocr_pdf(str(tmp))
                    st.metric("OCR words extracted", len(ocr_text.split()))
                    st.text_area("Full OCR text", ocr_text, height=400)

            st.markdown("---")
            st.markdown("**Full extract_text() result (what actually gets indexed):**")
            if st.button("Run full extract_text()", key="run_full_extract"):
                with st.spinner("Extracting + OCR + LLM cleanup... (may take 1-2 min for scanned PDFs)"):
                    full_text = extract_text(str(tmp))
                st.metric("Total words", len(full_text.split()))
                chunks = chunk_text(full_text)
                st.metric("Total chunks", len(chunks))

                st.download_button(
                    "📥 Download full extracted text",
                    full_text,
                    file_name=f"{test_pdf.name}_extracted.txt",
                    mime="text/plain"
                )
                st.text_area("Extracted text (scrollable)", full_text, height=500)
                if chunks:
                    st.markdown(f"**First 5 chunks:**")
                    for i, c in enumerate(chunks[:5]):
                        with st.expander(f"Chunk {i} ({len(c.split())} words)"):
                            st.text(c)

            # LLM cleanup preview — shows what LLM does to raw OCR
            st.markdown("**LLM Cleanup preview (on raw OCR text):**")
            st.caption("Paste raw OCR text below and see what the LLM reconstructs")
            raw_ocr_input = st.text_area("Paste raw OCR text here", height=200, key="llm_cleanup_input",
                                          placeholder="Paste the OCR output you want to clean...")
            if raw_ocr_input and st.button("🧠 Run LLM Cleanup", key="run_llm_cleanup"):
                with st.spinner("LLM cleaning OCR text..."):
                    cleaned = _llm_clean_ocr(raw_ocr_input)
                st.markdown("**LLM Output (clean structured text):**")
                st.text_area("Cleaned text", cleaned, height=300, key="llm_cleanup_output")

            # Cleanup temp file
            try:
                tmp.unlink()
            except Exception:
                pass

    # ── TAB B: Browse indexed chunks ──────────────────────────────────────────
    with diag_tab2:
        st.markdown("#### Browse all indexed chunks for a document")
        indexed = get_indexed_files()
        real_files = {k: v for k, v in indexed.items()
                      if k.lower() not in ("readme.txt", "readme.md", ".gitkeep")}

        if not real_files:
            st.warning("No documents indexed yet.")
        else:
            selected_doc = st.selectbox("Select document", sorted(real_files.keys()), key="diag_doc_select")
            if selected_doc:
                col1, col2 = st.columns(2)
                col1.metric("Chunks indexed", real_files[selected_doc]["chunks"])
                col2.metric("File hash", real_files[selected_doc]["hash"][:12] + "...")

                if st.button("Load chunks from ChromaDB", key="load_chunks"):
                    collection = get_collection()
                    try:
                        results = collection.get(where={"source": selected_doc})
                        ids = results["ids"]
                        docs = results["documents"]
                        st.success(f"Found {len(ids)} chunks in vector store")
                        st.markdown("**Sample chunks (first 5):**")
                        for i, (cid, doc) in enumerate(zip(ids[:5], docs[:5])):
                            with st.expander(f"Chunk: {cid}"):
                                st.text(doc)
                    except Exception as e:
                        st.error(f"Error loading chunks: {e}")

    # ── TAB C: Test retrieval ─────────────────────────────────────────────────
    with diag_tab3:
        st.markdown("#### Test what the retriever returns for a query")
        st.caption("This shows you exactly what context gets fed to the LLM when you ask a question.")

        test_query = st.text_input("Enter a test query", placeholder="e.g. inner diameter tolerance 7.3", key="diag_query")
        n_diag = st.slider("Number of chunks to retrieve", 1, 20, 8, key="diag_n")

        if test_query and st.button("🔍 Run Retrieval", key="run_retrieval"):
            collection = get_collection()
            total = collection.count()
            st.info(f"Vector store has {total} total chunks across all documents")

            results = search(test_query, n_results=n_diag)
            if not results:
                st.error("No results returned — vector store may be empty or query has no match")
            else:
                st.success(f"Retrieved {len(results)} chunks")
                st.markdown("**These chunks will be fed to the LLM as context:**")
                total_words = 0
                for i, r in enumerate(results):
                    wc = len(r["text"].split())
                    total_words += wc
                    with st.expander(f"Chunk {i+1} — {r['source']} ({wc} words)"):
                        st.text(r["text"])
                st.metric("Total context words sent to LLM", total_words)

                # Show the exact prompt that will be built
                st.markdown("---")
                st.markdown("**Exact prompt sent to LLM:**")
                context_parts = [f"[Source: {r['source']}]\n{r['text']}" for r in results]
                context = "\n\n---\n\n".join(context_parts)
                full_prompt = f"""The following is extracted content from the uploaded documents:

{context}

---
Based ONLY on the document content above, answer this question as specifically and completely as possible:
{test_query}

Include exact values, numbers, part numbers, and specifications. Cite the source document name."""
                st.text_area("Full prompt (read-only)", full_prompt, height=400)
