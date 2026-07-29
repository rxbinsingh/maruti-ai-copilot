# Excel vs PDF Reconciliation — Ideas & Roadmap

## The Problem
OCR-generated Excel files contain errors when compared to the original PDF/drawing.
Errors include: wrong signs, merged numbers, encoding artifacts, decimal shifts, missing symbols.

## Why Small LLMs (3B) Fail
- Can't hold enough context (full PDF + full Excel exceeds 4096 tokens)
- Hallucinate errors that don't exist
- Repeat outputs in loops
- Don't understand domain-specific notation (±, tolerances, specs)

---

## Solutions (Ranked by Feasibility)

### 1. Bigger Model on GPU Server (BEST)
- Use Qwen2.5-7B or 14B with 32K context
- Can compare entire document in one shot
- Response time: 5-10 seconds on RTX 3090
- Cost: ₹50-80K one-time (GPU machine)
- ACCURACY: ~90-95%

### 2. Vision Model (Qwen-VL or LLaVA)
- Model "sees" the scanned PDF as an image
- Reads values directly from the scan
- Compares against Excel cell-by-cell
- Needs: GPU, 16GB+ VRAM
- ACCURACY: ~85-90% (depends on scan quality)

### 3. Better OCR + Programmatic Diff
- Run PaddleOCR (our tool) on the PDF
- Run a SECOND independent OCR (Tesseract) on the same PDF
- Where two OCRs agree but differ from Excel = likely Excel error
- No LLM needed, fully deterministic
- Cost: Free (CPU)
- ACCURACY: ~70-80%

### 4. Template-Based Extraction
- Since all documents follow similar formats (GSIS-P, SMIR)
- Build custom parsers per document type
- Extract structured data from PDF using known layout
- Cell-by-cell comparison with Excel
- High accuracy for known formats, breaks on new formats
- ACCURACY: ~85% for known templates

### 5. Human-in-the-Loop with AI Suggestions
- System highlights SUSPICIOUS cells (high entropy, unusual patterns)
- Human reviews only flagged cells instead of entire document
- Reduces manual work by 60-70% even without fixing
- Works with current hardware

### 6. Fine-Tuned Small Model
- Collect 500+ examples of (incorrect cell, correct cell) pairs
- Fine-tune Qwen2.5-3B specifically for this task
- After fine-tuning: model specialized for YOUR error patterns
- Needs: ~200 labeled examples, one GPU session for training
- ACCURACY: ~80-85% after fine-tuning

### 7. Azure Document Intelligence (if company allows Azure)
- Microsoft's trained document extraction service
- Handles tables, forms, invoices natively
- Private endpoint available (no data leakage)
- Cost: Pay-per-page
- ACCURACY: ~95%

---

## Recommended Path

Phase 1 (NOW): Programmatic fixes (encoding, artifacts, obvious merges)
Phase 2 (GPU acquired): Deploy 7B model with 32K context — full comparison
Phase 3 (Data collected): Fine-tune on company-specific errors
Phase 4 (Scale): Template-based extraction for known document types

---

## What to Tell the Supervisor

"The Excel correction feature currently handles encoding errors and obvious artifacts.
For full intelligent comparison (detecting sign errors, spec mismatches, semantic issues),
we need a GPU machine with a larger AI model. With a ₹50-80K investment, this feature
alone could save 2-3 hours per document, which across 5 users handling 20+ documents/month
equals ~200-300 hours saved per month."
