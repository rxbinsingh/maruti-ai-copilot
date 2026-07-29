"""
Standalone test harness for Qwen2.5-VL-7B-Instruct on the Excel <-> PDF problem.

Goal: judge accuracy + speed BEFORE integrating into app.py. Renders one PDF page
to an image, asks the vision model to extract the inspection-standard rows, and
prints the result along with load time, generation time, and VRAM used.

Runs completely offline against a locally-downloaded HF model.

USAGE (from the project folder, Python 3.11):

    # smallest deps: torch, transformers>=4.49, accelerate, pymupdf, pillow
    #   4-bit GPU path additionally needs: bitsandbytes
    pip install "transformers>=4.49" accelerate pillow
    #   (torch + pymupdf you already have via the app)

    python test_qwen_vl.py --pdf "C:\\Users\\rstyt\\Downloads\\15815M50U00_T377.pdf" --page 1
    python test_qwen_vl.py --pdf <file.pdf> --page 2 --device cpu
    python test_qwen_vl.py --pdf <file.pdf> --page 1 --device cuda4bit --max-pixels 1500000

Notes for the T1000 (8GB VRAM):
  * bf16 weights are ~16GB -> will NOT fit on GPU. Use --device cuda4bit (bitsandbytes)
    or --device cpu (uses system RAM, slow).
  * If cuda4bit OOMs, lower --max-pixels (fewer vision tokens) or fall back to --device cpu.
"""

import argparse
import sys
import time
from pathlib import Path

DEFAULT_MODEL = r"D:\Copilot(Robin)\models\Qwen2.5-VL-7B-Instruct"

# What we ask the model to do. Tuned to faithfully read a Maruti SMIR/MIS
# inspection-standard page and emit structured, reconciliation-ready rows.
EXTRACTION_PROMPT = """This image is a page from a Maruti Suzuki inspection standard (SMIR / MIS) document.

Extract EVERY inspection row from the table. For each row output one pipe-separated line:
S.No | Inspection Item | Specification/Parameter | Method | Tool | Sampling | Stage

Rules:
- Copy numeric values EXACTLY as printed. Preserve tolerances (use ± for plus/minus),
  the diameter symbol Ø, and min/max notation (e.g. "Ø7.0±0.25", "0.3 MIN", "13.3±0.5").
- Do NOT invent rows or values. If a cell is blank, leave it blank.
- Skip page headers/footers and form/classification codes.
- Output only the pipe-separated rows, nothing else."""


def render_page(pdf_path: str, page_num: int, dpi: int):
    """Render a single 1-indexed PDF page to a PIL RGB image via PyMuPDF."""
    import fitz  # PyMuPDF
    from PIL import Image

    doc = fitz.open(pdf_path)
    if page_num < 1 or page_num > len(doc):
        raise ValueError(f"page {page_num} out of range (PDF has {len(doc)} pages)")
    page = doc[page_num - 1]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img = Image.frombytes("RGB", (pix.w, pix.h), pix.samples)
    doc.close()
    return img


def load_model(model_path: str, device: str, max_pixels: int):
    """Load Qwen2.5-VL. device: 'cuda4bit' | 'cuda' | 'cpu'."""
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    min_pixels = 256 * 28 * 28  # ~200k px floor keeps small text legible
    processor = AutoProcessor.from_pretrained(
        model_path, min_pixels=min_pixels, max_pixels=max_pixels
    )

    common = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if device == "cuda4bit":
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, quantization_config=bnb, device_map="auto", **common
        )
    elif device == "cuda":
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, device_map="auto", **common
        )
    else:  # cpu
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, device_map="cpu", **common
        )
    model.eval()
    return model, processor


def pick_device(requested: str) -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        try:
            import bitsandbytes  # noqa: F401
            return "cuda4bit"
        except Exception:
            print("[info] CUDA present but bitsandbytes missing -> falling back to CPU "
                  "(full bf16 won't fit 8GB VRAM). Install bitsandbytes for the GPU path.")
            return "cpu"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description="Test Qwen2.5-VL extraction on a PDF page.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to the local HF model dir")
    ap.add_argument("--pdf", required=True, help="Path to the PDF to test")
    ap.add_argument("--page", type=int, default=1, help="1-indexed page number")
    ap.add_argument("--dpi", type=int, default=200, help="Render DPI before the model downscales")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda4bit", "cuda", "cpu"])
    ap.add_argument("--max-pixels", type=int, default=1_200_000,
                    help="Vision-token budget cap (pixels). Lower this if the GPU OOMs.")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--save-image", default="", help="Optional path to save the rendered page PNG")
    args = ap.parse_args()

    if not Path(args.model).exists():
        sys.exit(f"[error] model dir not found: {args.model}\n"
                 f"        finish the huggingface download first.")
    if not Path(args.pdf).exists():
        sys.exit(f"[error] PDF not found: {args.pdf}")

    try:
        import torch  # noqa: F401
        import transformers
    except Exception as e:
        sys.exit(f"[error] missing deps: {e}\n        pip install \"transformers>=4.49\" accelerate torch pillow")
    print(f"[info] transformers {transformers.__version__}")

    device = pick_device(args.device)
    print(f"[info] device = {device}  |  max_pixels = {args.max_pixels}  |  dpi = {args.dpi}")

    print(f"[info] rendering page {args.page} of {Path(args.pdf).name} ...")
    img = render_page(args.pdf, args.page, args.dpi)
    print(f"[info] rendered image size = {img.size[0]}x{img.size[1]} px")
    if args.save_image:
        img.save(args.save_image)
        print(f"[info] saved rendered page -> {args.save_image}")

    print(f"[info] loading model from {args.model} ... (first load can take a while)")
    t0 = time.time()
    model, processor = load_model(args.model, device, args.max_pixels)
    print(f"[info] model loaded in {time.time() - t0:.1f}s")

    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": EXTRACTION_PROMPT}],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    n_vision_tokens = int((inputs["input_ids"] == model.config.image_token_id).sum()) \
        if hasattr(model.config, "image_token_id") else -1
    print(f"[info] prompt tokens = {inputs['input_ids'].shape[1]}"
          + (f"  (vision tokens ~= {n_vision_tokens})" if n_vision_tokens >= 0 else ""))

    import torch
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    print("[info] generating ...")
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(gen, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)[0]
    dt = time.time() - t1

    print("\n" + "=" * 70)
    print("EXTRACTED ROWS")
    print("=" * 70)
    print(answer.strip())
    print("=" * 70)
    n_out = gen.shape[1]
    print(f"\n[timing] generation {dt:.1f}s  |  {n_out} tokens  |  {n_out / max(dt, 1e-9):.1f} tok/s")
    if device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"[vram]   peak allocated = {peak:.2f} GB")


if __name__ == "__main__":
    main()
