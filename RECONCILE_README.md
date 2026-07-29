# Excel ↔ PDF Reconciliation (`reconcile.py`)

A standalone, **fully-local** tool that verifies an OCR-generated inspection Excel
(Simplified Excel) against its source PDF (MISP) and produces a corrected Excel.

The PDF is the **source of truth**. The tool flags OCR errors in the Excel,
auto-computes tolerance limits, lets a human review/edit every cell, and preserves
the fixed 19-column schema on download.

## Run

```bash
streamlit run reconcile.py
# opens http://localhost:8501
```

Upload the **PDF** and the **Excel**, then work top-to-bottom.

## What it does

1. **Reads the PDF**
   - *Digital PDF* (has a text layer) → `pdfplumber` extracts the inspection table.
     Instant, no GPU, no ML — runs on any machine.
   - *Scanned PDF* (image only) → **Qwen2.5-VL** reads the pages (workstation only;
     see below). If unavailable, the zoomable page image is still shown and the
     deterministic fixes still work.
2. **Aligns** each Excel row to its PDF row (sequence alignment) and shows the PDF
   **Item / Spec / Method / Sampling** as read-only `📄` columns beside the Excel cells.
3. **Flags** each Parameter in the `Δ` column:
   - `✓` deterministic OCR fix **confirmed by the PDF** (numbers match, PDF shows `±`)
   - `🔧` deterministic OCR fix (`+`→`±`, `¥`→`-`, `:selected:` removed) not cross-checked
   - `⚠` Excel text differs from the aligned PDF — review against the image
4. **Edits** — every Excel cell is editable in the grid. Toggle *"Show only rows
   needing attention"* to focus on the flagged rows.
5. **Buttons**
   - *Apply OCR fixes to Parameter* — applies all `✓`/`🔧` suggestions
   - *Recompute limits from Parameter* — fills Lower/Target/Upper/Decimal Places
     from each tolerance (`7.3±0.25` → 7.05 / 7.3 / 7.55, 2 dp)
   - *Renumber Operation number* — 1…n over content rows
   - *Build corrected Excel* — writes changes back into the original workbook
     (schema preserved) and offers the download

## Fixed schema (never changes)

`VENDOR CODE, Part number, Model No., Operation number, MIC Name, Inspection Item,
Parameter, Lower Limit, Target Value, Upper Limit, Decimal Places, UOM,
Inspection Method, Inspection Tool, Info Field 1, Info Field 2, Info Field 3,
Issue date, Long Text`

Only cell **values** change; column names and order are validated on upload and
preserved on download.

## Scanned PDFs (workstation)

Scanned pages use **Qwen2.5-VL** (4-bit). It's lazy-loaded — `torch`/`transformers`
are only imported when a scanned PDF is actually processed, so the digital path stays
dependency-light.

```bash
# point at a local model dir (default is the 7B path below); 3B is recommended for 8GB GPUs
set RECONCILE_VLM=D:\Copilot(Robin)\models\Qwen2.5-VL-3B-Instruct   # Windows
```

Needs a GPU + `transformers>=4.49`, `accelerate`, `bitsandbytes`. Validate with
`test_qwen_vl.py` first. Cloud OCR is intentionally **not** used (fully-local rule).

## Scanned PDFs — CPU, no GPU (Docling + RapidOCR)

The default scanned backend is **Docling + RapidOCR/PP-OCRv6** (ONNX). It runs
**CPU-only** — no GPU, no Paddle — and reads the Specification/Item columns
accurately with `±` preserved. Slow on CPU (~1 min/page, cached per file); fast on
a GPU. Falls back to Qwen2.5-VL if configured, else to image-only + deterministic fixes.

```bash
pip install docling rapidocr-onnxruntime
```

## Row alignment (embedding-based)

PDF rows are matched to Excel rows with **`all-MiniLM-L6-v2` embeddings**
(Needleman–Wunsch over cosine similarity), which tolerates OCR noise
(`MFASAREMEN` ≈ `Measurement`) far better than string matching. Falls back to
difflib if sentence-transformers is unavailable.

## UI

Tabbed workflow — **Review & Fix** (filters: needs-attention / confirmed / review /
clean, MIC category, search; editable grid with inline `📄` PDF ground-truth columns),
**PDF** (zoom / fit / page), **Export** (before→after change summary + download).

## Dependencies
SMIR
- Digital path: `streamlit, pandas, openpyxl, pdfplumber, pymupdf` — CPU, no GPU.
- Alignment: `sentence-transformers` (already in the app stack).
- Scanned path: `docling, rapidocr-onnxruntime` — CPU.
- Scanned GPU tier (optional): `transformers>=4.49, accelerate, bitsandbytes` (Qwen2.5-VL).

## Notes / limits

- Alignment is ~90%+ on the sample but not perfect (the MISP PDF is hierarchical and
  its table extraction is messy). That's why it's **human-in-the-loop**: the
  deterministic fixes don't depend on alignment, and the reviewer confirms the rest
  against the zoomable PDF.
- One-sided specs (`0.3 MIN`, `33 MAX`), references (`AS PER SOP...`), and
  parenthesised values (`(3.0)`) correctly produce **no** limits.
