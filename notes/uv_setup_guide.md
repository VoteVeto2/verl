# 🚀 Step-by-Step: Setting Up `verl` with `uv`

**What is `uv`?** It's a blazingly fast Python package installer (10-100x faster than pip) and virtual environment manager written in Rust. Perfect for quickly setting up `verl`.

---

## ✅ Prerequisites
- **Python**: 3.10 or higher
- **CUDA**: 12.1 or higher (12.4+ recommended)
- **OS**: Windows (WSL2), Linux, or macOS
- **GPU**: NVIDIA GPU with CUDA support

---

## 📦 Step 1: Install `uv`

### On Windows (PowerShell)
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### On Linux/macOS
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Verify Installation
```bash
uv --version
# Expected: uv 0.x.x (or latest)
```

---

## 📂 Step 2: Navigate to the `verl` Repository

```bash
cd c:\Users\votev\Documents\Git\verl
```

---

## 🐍 Step 3: Create a Virtual Environment with `uv`

`uv` automatically creates isolated environments. Use Python 3.10 (recommended for `verl`):

```bash
uv venv --python 3.10
```

This creates a `.venv` folder in your current directory.

---

## 🔌 Step 4: Activate the Virtual Environment

### On Windows (PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
```

### On Windows (CMD)
```cmd
.venv\Scripts\activate.bat
```

### On Linux/macOS
```bash
source .venv/bin/activate
```

You should see `(.venv)` in your terminal prompt.

---

## 📥 Step 5: Install PyTorch with CUDA

**IMPORTANT:** Install PyTorch first to avoid version conflicts with vLLM/SGLang.

### For CUDA 12.1
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### For CUDA 12.4 (Recommended)
```bash
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Verify:
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
# Expected: 2.x.x+cu121 (or cu124)
#           True
```

---

## 🛠️ Step 6: Install `verl` Dependencies

### Option A: Quick Install (FSDP only, no Megatron)
```bash
uv pip install -e . --no-deps
uv pip install -r requirements.txt
```

### Option B: With vLLM (for inference)
```bash
uv pip install -e . --no-deps
uv pip install -r requirements.txt
uv pip install vllm==0.8.4
```

### Option C: With SGLang (for multi-turn, tool-calling)
```bash
uv pip install -e . --no-deps
uv pip install -r requirements.txt
uv pip install "sglang[srt,openai]==0.5.2"
```

---

## 🔧 Step 7: Install Flash Attention 2 (Recommended for Speed)

```bash
uv pip install flash-attn --no-build-isolation
```

This may take 5-10 minutes to compile. If it fails, you can skip this step (will use slower attention).

---

## ✅ Step 8: Verify Installation

```bash
python -c "import verl; print(verl.__version__)"
# Expected: 0.5.x (or latest)

python -c "import ray; import transformers; print('All good!')"
# Expected: All good!
```

---

## 🎯 Step 9: Test with a Minimal Example

Create a test script `test_verl.py`:

```python
import verl
import torch
from transformers import AutoTokenizer

print(f"verl version: {verl.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Load a sample tokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
print(f"Tokenizer loaded: {tokenizer.__class__.__name__}")
```

Run it:
```bash
python test_verl.py
```

Expected output:
```
verl version: 0.5.x
PyTorch version: 2.x.x+cu124
CUDA available: True
Tokenizer loaded: QWenTokenizer
```

---

## 🐛 Common Issues

### Problem: `uv` not found after installation
**Solution:** Restart your terminal or add `uv` to your PATH manually:
- Windows: `C:\Users\YourName\.cargo\bin`
- Linux/macOS: `~/.cargo/bin`

### Problem: `torch.cuda.is_available()` returns `False`
**Solution:** 
1. Check NVIDIA driver: `nvidia-smi`
2. Reinstall PyTorch with the correct CUDA version.

### Problem: Flash Attention installation fails
**Solution:** You can skip it for now. It's an optimization, not a requirement.

### Problem: Version conflicts with vLLM
**Solution:** Use the exact version from `setup.py`:
```bash
uv pip install "vllm>=0.7.3,<=0.9.1"
```

---

## 🎓 Next Steps

Now that `verl` is installed, proceed to:
- **Week 1** of your onboarding plan (`onboard_plan.md`)
- **Week 1** of the interview prep guide (`interview_prep.md`)

Your first task: Run the SFT example:
```bash
cd examples/sft/gsm8k
bash run_qwen_05_peft.sh
```

---

**Pro Tip:** `uv` is MUCH faster than `pip`. Use it for all future installations:
```bash
uv pip install <package>  # Instead of pip install <package>
```

Good luck! 🚀
