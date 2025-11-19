#!/usr/bin/env python3
"""
Test script to verify verl + Colab setup compatibility.
Run this locally to ensure everything is configured correctly before uploading to Colab.

Usage:
    python test_colab_compatibility.py
"""

import sys
import subprocess
from pathlib import Path

def check_command(cmd, description):
    """Check if a command exists."""
    try:
        result = subprocess.run(
            cmd, 
            shell=True, 
            capture_output=True, 
            text=True,
            timeout=5
        )
        print(f"✅ {description}: OK")
        return True
    except Exception as e:
        print(f"❌ {description}: FAILED - {e}")
        return False

def check_python_version():
    """Check Python version."""
    version = sys.version_info
    if version.major == 3 and version.minor >= 9:
        print(f"✅ Python version: {version.major}.{version.minor}.{version.micro} (OK)")
        return True
    else:
        print(f"❌ Python version: {version.major}.{version.minor}.{version.micro} (Need 3.9+)")
        return False

def check_imports():
    """Check if critical packages can be imported."""
    packages = [
        ("torch", "PyTorch"),
        ("ray", "Ray"),
        ("transformers", "HuggingFace Transformers"),
        ("datasets", "HuggingFace Datasets"),
        ("peft", "PEFT (LoRA)"),
        ("hydra", "Hydra Config"),
    ]
    
    all_ok = True
    for package, name in packages:
        try:
            __import__(package)
            print(f"✅ {name}: Installed")
        except ImportError:
            print(f"❌ {name}: NOT installed")
            all_ok = False
    
    return all_ok

def check_verl():
    """Check if verl can be imported."""
    try:
        import verl
        print(f"✅ verl: Installed")
        
        # Try importing key components
        from verl.single_controller.base import Worker
        from verl.single_controller.ray.base import RayResourcePool
        print("✅ verl core components: OK")
        return True
    except Exception as e:
        print(f"❌ verl: FAILED - {e}")
        return False

def check_cuda():
    """Check CUDA availability."""
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✅ CUDA: Available")
            print(f"   GPU: {device_name}")
            print(f"   Memory: {memory:.1f} GB")
            return True
        else:
            print("⚠️  CUDA: Not available (CPU only)")
            print("   This is OK for Colab (GPU will be available there)")
            return True  # Not a failure for local dev
    except Exception as e:
        print(f"❌ CUDA check failed: {e}")
        return False

def check_colab_files():
    """Check if Colab notebooks exist."""
    colab_dir = Path(__file__).parent
    files = [
        "verl_colab_training.ipynb",
        "simple_setup.ipynb",
        "README.md",
        "QUICK_REFERENCE.md"
    ]
    
    all_exist = True
    for file in files:
        file_path = colab_dir / file
        if file_path.exists():
            size = file_path.stat().st_size / 1024
            print(f"✅ {file}: Found ({size:.1f} KB)")
        else:
            print(f"❌ {file}: NOT FOUND")
            all_exist = False
    
    return all_exist

def check_ray():
    """Check if Ray can initialize."""
    try:
        import ray
        if ray.is_initialized():
            ray.shutdown()
        
        ray.init(num_cpus=1, ignore_reinit_error=True)
        print("✅ Ray: Can initialize")
        ray.shutdown()
        return True
    except Exception as e:
        print(f"❌ Ray initialization failed: {e}")
        return False

def main():
    print("=" * 60)
    print("verl + Colab Compatibility Test")
    print("=" * 60)
    print()
    
    results = []
    
    print("📋 Checking System...")
    results.append(check_python_version())
    print()
    
    print("📦 Checking Package Installations...")
    results.append(check_imports())
    print()
    
    print("🔧 Checking verl Installation...")
    results.append(check_verl())
    print()
    
    print("🎮 Checking CUDA/GPU...")
    results.append(check_cuda())
    print()
    
    print("📓 Checking Colab Files...")
    results.append(check_colab_files())
    print()
    
    print("☁️  Checking Ray...")
    results.append(check_ray())
    print()
    
    print("=" * 60)
    if all(results):
        print("✅ ALL CHECKS PASSED!")
        print()
        print("Next steps:")
        print("1. Upload notebooks to Google Colab")
        print("2. Select GPU runtime in Colab")
        print("3. Run simple_setup.ipynb first")
        print("4. Then try verl_colab_training.ipynb")
    else:
        print("❌ SOME CHECKS FAILED")
        print()
        print("To fix:")
        print("1. Make sure you're in the verl environment")
        print("2. Run: pip install -r requirements.txt")
        print("3. Check that verl is installed: pip install -e .")
    print("=" * 60)
    
    return 0 if all(results) else 1

if __name__ == "__main__":
    sys.exit(main())
