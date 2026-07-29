# Maruti AI Copilot

## Setup (on the workstation)

1. Install Python 3.11 from python.org (check "Add to PATH")
2. Open Command Prompt in this folder
3. Run: `pip install -r requirements.txt`
4. For GPU support: `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124`
5. Place model files in `models/` folder (both .gguf parts)
6. Run: `start.bat`
7. Open: http://localhost:8501

## Model

Using: Qwen2.5-7B-Instruct-Q4_K_M (split into 2 files)
- qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
- qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf

Both must be in models/ folder.

## Hardware

- Intel Xeon W-2245, 32GB RAM, NVIDIA T1000 8GB
- GPU accelerated: ~3-5 sec responses
- Serves 4-5 users via browser

## For other users

Open in browser: http://[WORKSTATION-IP]:8501
