#!/usr/bin/env python3
"""
Fixed installation script for verl in Google Colab.
Resolves numpy binary incompatibility issues.

Run this in a Colab cell:
    !wget https://raw.githubusercontent.com/.../install_verl_colab.py
    !python install_verl_colab.py

Or copy-paste the code directly into a Colab cell.
"""

import subprocess
import sys

def run_command(cmd, description):
    """Run a shell command and print status."""
    print(f"\n{'='*60}")
    print(f"📦 {description}")
    print(f"{'='*60}")
    try:
        subprocess.run(cmd, shell=True, check=True)
        print(f"✅ {description} - SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED: {e}")
        return False

def main():
    print("""
    ╔════════════════════════════════════════════════════════╗
    ║  verl Installation for Google Colab (FIXED VERSION)   ║
    ║  Resolves numpy binary incompatibility                 ║
    ╚════════════════════════════════════════════════════════╝
    """)
    
    steps = [
        (
            "pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121",
            "Installing PyTorch with CUDA 12.1"
        ),
        (
            "pip uninstall -y tensorflow",
            "Uninstalling TensorFlow to prevent compatibility issues"
        ),
        (
            "pip install \"numpy<2\"",
            "Downgrading numpy to <2 for compatibility"
        ),
        (
            "git clone -q https://github.com/volcengine/verl.git 2>/dev/null || true",
            "Cloning verl repository"
        ),
        (
            "pip install -q -e ./verl --no-deps",
            "Installing verl (no dependencies)"
        ),
        (
            "pip install -q accelerate codetiming datasets dill hydra-core liger-kernel peft pyarrow pybind11 pylatexenc ray[default] torchdata transformers wandb packaging uvicorn fastapi latex2sympy2_extended math_verify tensorboard",
            "Installing verl dependencies"
        ),
        (
            "pip uninstall -y tensordict >/dev/null 2>&1 || true",
            "Removing old tensordict"
        ),
        (
            "pip install --no-cache-dir 'tensordict>=0.8.0,<=0.10.0,!=0.9.0'",
            "Installing tensordict (compiled against current numpy)"
        ),
        (
            "pip install vllm==0.8.4",
            "Installing vLLM 0.8.4"
        ),
    ]
    
    success_count = 0
    total_steps = len(steps)
    
    for cmd, description in steps:
        if run_command(cmd, description):
            success_count += 1
    
    print(f"\n{'='*60}")
    print(f"📊 Installation Summary")
    print(f"{'='*60}")
    print(f"✅ Successful: {success_count}/{total_steps}")
    print(f"❌ Failed: {total_steps - success_count}/{total_steps}")
    
    if success_count == total_steps:
        print("""
        ╔════════════════════════════════════════════════════════╗
        ║  ✅ INSTALLATION COMPLETE!                             ║
        ║                                                        ║
        ║  Next steps:                                          ║
        ║  1. Restart the runtime (Runtime → Restart runtime)  ║
        ║  2. Test with: import verl                           ║
        ║  3. Run: python -c "import verl; print('Success!')"  ║
        ╚════════════════════════════════════════════════════════╝
        """)
        return 0
    else:
        print("""
        ╔════════════════════════════════════════════════════════╗
        ║  ⚠️  INSTALLATION HAD ISSUES                           ║
        ║                                                        ║
        ║  Try the nuclear option:                              ║
        ║  1. Runtime → Factory reset runtime                   ║
        ║  2. Run this script again                             ║
        ╚════════════════════════════════════════════════════════╝
        """)
        return 1

if __name__ == "__main__":
    sys.exit(main())
