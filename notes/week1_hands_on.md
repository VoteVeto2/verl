# 🛠️ Week 1 Hands-On Guide: Installation, Storage & Ray

This guide covers the three specific tasks you asked for. Since you are new to this, I've broken it down into copy-pasteable steps.

---

## 1️⃣ Task 1: Installation (The "Happy Path")

Since `conda` failed for you (likely not in your PATH), we will use **`uv`**. It's faster and easier.

### Step 1.1: Install `uv`
Run this in your **PowerShell** terminal:
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
*If it says command not found after installing, restart your terminal.*

### Step 1.2: Create the Environment
Navigate to your `verl` folder and create a virtual environment:
```powershell
cd c:\Users\votev\Documents\Git\verl
uv venv --python 3.10
```

### Step 1.3: Activate & Install
Activate the environment:
```powershell
.\.venv\Scripts\Activate.ps1
```
*(If you see a security error, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` and try again)*

Now install the core dependencies (PyTorch + verl):
```powershell
# 1. Install PyTorch (CUDA 12.4)
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. Install verl in editable mode
uv pip install -e . --no-deps

# 3. Install other requirements
uv pip install -r requirements.txt
```

---

## 2️⃣ Task 2: Storage Backend (HDFS Mocking)

**The Concept:**
`verl` abstracts storage in `verl/utils/hdfs_io.py`. It doesn't use a complex HDFS python library. Instead, it simply runs shell commands like `hdfs dfs -cp ...` using `os.system()`.

**How to Mock it:**
To "mock" it, we just need to intercept those `os.system` calls and print them instead of running them.

### Step 2.1: Create the Mock Script
Create a new file named `mock_hdfs_test.py` in your `verl` directory with this content:

```python
import os
from unittest.mock import patch
from verl.utils import hdfs_io

# 1. Define our "Mock" function
def mock_system_call(command):
    print(f"🔍 [MOCK] Intercepted System Command: {command}")
    return 0  # Return 0 to simulate success

# 2. The Test
def test_hdfs_operations():
    print("--- Starting HDFS Mock Test ---")
    
    # We use 'patch' to replace os.system with our mock function
    with patch('os.system', side_effect=mock_system_call):
        
        # Test 1: Check if file exists
        print("\n1. Testing exists():")
        fake_path = "hdfs://cluster/user/data/dataset.parquet"
        exists = hdfs_io.exists(fake_path)
        
        # Test 2: Make directory
        print("\n2. Testing makedirs():")
        hdfs_io.makedirs("hdfs://cluster/user/new_folder")
        
        # Test 3: Copy file
        print("\n3. Testing copy():")
        hdfs_io.copy("local_file.txt", "hdfs://cluster/backup/local_file.txt")

if __name__ == "__main__":
    # We need to fake the 'hdfs' binary path for the logic to work
    hdfs_io._HDFS_BIN_PATH = "/usr/bin/hdfs" 
    test_hdfs_operations()
```

### Step 2.2: Run the Mock
```powershell
python mock_hdfs_test.py
```
**What you will see:** Instead of crashing (because you don't have HDFS), it will print the exact `hdfs dfs -...` commands it *would* have run. This proves you understand how the abstraction works!

---

## 3️⃣ Task 3: Ray Cluster (Local)

**The Concept:**
`verl` uses Ray to manage the "Actors" (the LLMs generating text) and the "Learners" (the GPUs training the model). Ray lets them talk to each other even if they are on different machines.

### Step 3.1: Start the Ray Head Node
Open a **new** terminal window (keep your current one open).
Activate your environment again:
```powershell
cd c:\Users\votev\Documents\Git\verl
.\.venv\Scripts\Activate.ps1
```

Run this command to start the cluster:
```powershell
ray start --head --port=6379 --dashboard-host=0.0.0.0
```

### Step 3.2: Verify it's Running
You should see output saying:
> *Local node with id ... is started.*
> *View the dashboard at http://127.0.0.1:8265*

Open your browser and go to `http://127.0.0.1:8265`. You will see the Ray Dashboard!

### Step 3.3: Run a Test Script
Create a file `test_ray_cluster.py`:

```python
import ray

# Connect to the existing cluster we just started
ray.init(address="auto")

@ray.remote
def hello_world():
    return "Hello from the Ray Cluster!"

# Launch the task
future = hello_world.remote()
print(ray.get(future))
```

Run it:
```powershell
python test_ray_cluster.py
```

### Step 3.4: Stop the Cluster
When you are done, run:
```powershell
ray stop
```

---

## 4️⃣ BONUS Task: Training in Google Colab (Cloud GPU)

**The Concept:**
Don't have a local GPU? No problem! You can train verl models using Google Colab's free GPU runtime. This is perfect for learning and experimenting with the 0.5B toy model.

### Why Colab?
- ✅ **Free GPU access** (T4 with 16GB VRAM)
- ✅ **No installation hassles** on your local machine
- ✅ **Ideal for 0.5B-3B models** with LoRA
- ✅ **Great for your onboarding plan**

### Step 4.1: Access the Colab Notebooks
Navigate to the `colab/` folder in the verl repository:
```powershell
cd c:\Users\votev\Documents\Git\verl\colab
ls
```

You'll find:
- 📓 `simple_setup.ipynb` - Quick verification (10 min)
- 📓 `verl_colab_training.ipynb` - Full training pipeline (30-60 min)
- 📖 `README.md` - Comprehensive guide
- 📋 `QUICK_REFERENCE.md` - Cheat sheet

### Step 4.2: Upload to Google Colab

**Option A: Direct Upload**
1. Go to [Google Colab](https://colab.research.google.com/)
2. Click **File → Upload notebook**
3. Select `verl\colab\simple_setup.ipynb`
4. **Runtime → Change runtime type → GPU (T4)**

**Option B: From GitHub** (if you push to your fork)
1. Push the `colab/` folder to your verl fork
2. In Colab: **File → Open notebook → GitHub**
3. Enter your repository URL

### Step 4.3: Run the Simple Setup (First Time)
This verifies everything works:
```python
# The notebook will:
# 1. Check GPU availability
# 2. Install PyTorch + verl
# 3. Test Ray workers
# 4. Load a small model
```

Expected output:
```
✅ GPU detected: Tesla T4
✅ PyTorch version: 2.1.0+cu121
✅ verl imported successfully!
✅ Ray initialized with 1 GPU
✅ Worker operations successful!
```

### Step 4.4: Train Your First Model
Once verification passes, try the full training notebook:
```python
# verl_colab_training.ipynb will:
# 1. Download Qwen2.5-0.5B model (toy model!)
# 2. Prepare GSM8K math dataset
# 3. Train with GRPO algorithm
# 4. Save checkpoints to Google Drive
```

**Training time**: ~30-45 minutes on T4 GPU for 1 epoch

### Step 4.5: Key Differences from Local Training

| Aspect | Local Setup | Colab Setup |
|--------|-------------|-------------|
| **GPU** | Your NVIDIA GPU | T4 (free) or A100 (paid) |
| **Installation** | Manual | Automated in notebook |
| **Persistence** | Local disk | Must save to Google Drive |
| **Session** | Unlimited | 12hr limit (free tier) |
| **Best for** | Production | Learning & experiments |

### Memory Optimization Tricks Used:
The Colab notebooks use several techniques to fit models in limited GPU memory:

1. **LoRA (Low-Rank Adaptation)**
   ```yaml
   lora_rank: 32  # Only train ~5M params instead of 500M
   ```

2. **CPU Offloading**
   ```yaml
   param_offload: true      # Move weights to RAM when not training
   optimizer_offload: true  # Move optimizer states to RAM
   ```

3. **Conservative GPU Usage**
   ```yaml
   gpu_memory_utilization: 0.1  # Leave 90% free for model
   ```

4. **Small Batches**
   ```yaml
   train_batch_size: 1  # Process one sample at a time
   ```

### Quick Reference Commands for Colab:
```python
# Check GPU
!nvidia-smi

# Mount Google Drive (save checkpoints!)
from google.colab import drive
drive.mount('/content/drive')

# Monitor training
!watch -n 5 nvidia-smi  # Update every 5 seconds

# Download checkpoint from Drive to local
from google.colab import files
files.download('/content/drive/MyDrive/verl_checkpoints/model.pt')
```

### Troubleshooting Colab:

**Problem: "Out of Memory"**
```yaml
# In the config, reduce these:
max_model_len: 512          # Was 1536
max_response_length: 512    # Was 1024
gpu_memory_utilization: 0.05  # Was 0.1
```

**Problem: "Session disconnected"**
- Save checkpoints frequently: `save_freq: 5`
- Use Colab Pro for 24hr sessions
- Mount Google Drive before training starts

**Problem: "Too slow"**
- Normal for T4 GPU (5-10 min per step)
- Upgrade to Colab Pro for A100 (3x faster)
- Reduce `total_epochs` to 1 for testing

### What You'll Learn from Colab Training:
✅ How verl handles single-GPU setups  
✅ Memory optimization techniques (crucial for real work)  
✅ GRPO algorithm basics (simpler than PPO)  
✅ Checkpoint management  
✅ Monitoring GPU usage  

---

## 🎯 Summary Checklist
- [ ] `uv` installed and environment active? (Local)
- [ ] `mock_hdfs_test.py` ran and showed intercepted commands? (Local)
- [ ] Ray dashboard opened in browser? (Local)
- [ ] Colab GPU verified and simple_setup.ipynb passed? (Cloud)
- [ ] First training run completed in Colab? (Cloud - Optional)

**Choose Your Path:**
- 🏠 **Local Setup** (Tasks 1-3): If you have an NVIDIA GPU
- ☁️ **Colab Setup** (Task 4): If you want cloud-based training
- 🚀 **Both**: Best for learning! Local for development, Colab for experiments

You are now ready for Week 2! 🚀
