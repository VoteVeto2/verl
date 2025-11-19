# 🚀 verl Training in Google Colab

This folder contains resources for training **verl** models using Google Colab's free GPU runtime.

---

## 🚨 COMMON ISSUE: Numpy Binary Incompatibility

**If you see this error:**
```
ValueError: numpy.dtype size changed, may indicate binary incompatibility
```

**Quick Fix:** See [`PASTE_THIS_IN_COLAB.py`](PASTE_THIS_IN_COLAB.py) for a ready-to-use cell, or read the full solution in [`FIX_NUMPY_ERROR.md`](FIX_NUMPY_ERROR.md).

**TL;DR:** Reinstall tensordict with:
```python
!pip uninstall -y tensordict
!pip install --no-cache-dir "tensordict>=0.8.0,<=0.10.0,!=0.9.0"
# Then restart runtime
```

---

## 📂 Files

| File | Description | Difficulty |
|------|-------------|------------|
| `verl_colab_training.ipynb` | Complete training pipeline for Qwen2.5-0.5B with GRPO | ⭐⭐⭐ Intermediate |
| `simple_setup.ipynb` | Minimal setup to verify verl installation | ⭐ Beginner |

## 🎯 Quick Start

### Option 1: Full Training Pipeline

1. Open [`verl_colab_training.ipynb`](https://colab.research.google.com/) in Google Colab
2. **Runtime → Change runtime type** → Select **T4 GPU** (or A100 with Colab Pro)
3. Run all cells (estimated time: 30-60 minutes)
4. Your trained model will be saved to Google Drive

### Option 2: Quick Verification Setup

1. Open `simple_setup.ipynb` in Google Colab
2. Run all cells to verify installation (~10 minutes)
3. Test verl Ray API with minimal examples

## ⚙️ System Requirements

### Minimum (Free Tier):
- **GPU**: Tesla T4 (16GB VRAM)
- **RAM**: 12GB (High-RAM setting)
- **Disk**: ~15GB free space
- **Model**: Qwen2.5-0.5B with LoRA

### Recommended (Colab Pro):
- **GPU**: A100 (40GB VRAM)
- **RAM**: 32GB
- **Disk**: ~30GB free space
- **Model**: Up to Qwen2.5-3B with LoRA

## 📊 What Models Can You Train?

| Model Size | Free Tier (T4) | Colab Pro (A100) | Notes |
|------------|----------------|------------------|-------|
| **0.5B** | ✅ Yes | ✅ Yes | Recommended for beginners |
| **1.5B** | ⚠️ Tight | ✅ Yes | Requires CPU offloading |
| **3B** | ❌ No | ✅ Yes | LoRA + aggressive offloading |
| **7B+** | ❌ No | ⚠️ Difficult | Need multi-GPU (not in Colab) |

## 🛠️ Memory Optimization Techniques Used

Our notebooks implement several techniques to fit models in Colab:

1. **LoRA (Low-Rank Adaptation)**
   - Reduces trainable parameters by ~99%
   - Only trains small adapter matrices
   - Example: 0.5B model → only ~5M trainable params

2. **CPU Offloading**
   ```yaml
   param_offload: true      # Move parameters to CPU RAM
   optimizer_offload: true  # Move optimizer states to CPU
   ```

3. **Gradient Checkpointing**
   ```yaml
   enable_gradient_checkpointing: true
   ```

4. **Conservative GPU Memory**
   ```yaml
   gpu_memory_utilization: 0.1  # Only use 10% for vLLM cache
   ```

5. **Small Batch Sizes**
   ```yaml
   train_batch_size: 1
   ppo_micro_batch_size_per_gpu: 1
   ```

## 🧪 Training Algorithms Supported

| Algorithm | Description | Suitable for Colab? |
|-----------|-------------|---------------------|
| **GRPO** | Simplified PPO without critic model | ✅ Yes (recommended) |
| **PPO** | Full Proximal Policy Optimization | ⚠️ Requires more memory |
| **REINFORCE++** | Enhanced REINFORCE algorithm | ✅ Yes |
| **RLOO** | REINFORCE Leave-One-Out | ✅ Yes |

## 📚 Datasets You Can Use

### Pre-configured in notebooks:
- **GSM8K**: Grade school math (8K problems)
- **HumanEval**: Python code generation
- **MATH**: Advanced mathematics
- **ARC**: AI2 Reasoning Challenge

### How to add your own dataset:
```python
# Convert to parquet format
from datasets import load_dataset

dataset = load_dataset("your/dataset")
dataset.to_parquet("/content/data/train.parquet")
```

## 🔧 Common Issues & Solutions

### Issue: Out of Memory (OOM)

**Solutions:**
1. Reduce `max_model_len` from 1536 to 1024 or 512
2. Set `gpu_memory_utilization: 0.05` (lower)
3. Enable more aggressive offloading
4. Use smaller batch sizes

```yaml
# Add to config
actor_rollout_ref.rollout.max_model_len: 1024
actor_rollout_ref.rollout.gpu_memory_utilization: 0.05
```

### Issue: Session Timeout

**Solution:** Mount Google Drive and save checkpoints frequently
```yaml
trainer.save_freq: 10  # Save every 10 steps instead of 20
```

### Issue: Slow Training

**Expected behavior:**
- T4 GPU: ~5-10 minutes per training step
- A100 GPU: ~1-3 minutes per training step

**Optimizations:**
- Reduce `total_epochs` to 1
- Use smaller models (0.5B instead of 1.5B)
- Reduce validation frequency: `test_freq: 10`

### Issue: vLLM Installation Fails

**Solution:** Use specific version compatible with CUDA 12.1
```bash
!pip install vllm==0.8.4
```

## 📖 Tutorial Flow

### Beginner Path (2-3 hours):
1. ✅ Start with `simple_setup.ipynb`
2. ✅ Understand Ray basics
3. ✅ Run minimal training example
4. ✅ Modify hyperparameters

### Intermediate Path (4-6 hours):
1. ✅ Run full `verl_colab_training.ipynb`
2. ✅ Train on GSM8K dataset
3. ✅ Evaluate model performance
4. ✅ Experiment with different configs

### Advanced Path (1-2 days):
1. ✅ Try different algorithms (PPO, REINFORCE++)
2. ✅ Use custom datasets
3. ✅ Implement custom reward functions
4. ✅ Fine-tune larger models (1.5B, 3B)

## 🎓 Learning Resources

### verl Documentation:
- [Installation Guide](https://verl.readthedocs.io/en/latest/start/install.html)
- [GRPO Tutorial](https://verl.readthedocs.io/en/latest/algo/grpo.html)
- [PPO Tutorial](https://verl.readthedocs.io/en/latest/algo/ppo.html)

### Papers:
- [HybridFlow (verl)](https://arxiv.org/abs/2409.19256) - System design paper
- [GRPO](https://arxiv.org/abs/2402.03300) - Group Relative Policy Optimization

### Community:
- [GitHub Discussions](https://github.com/volcengine/verl/discussions)
- [Slack Channel](https://join.slack.com/t/verl-project/shared_invite/...)

## 🔬 Experiment Ideas

### 1. Hyperparameter Tuning
```yaml
# Try different learning rates
actor_rollout_ref.actor.optim.lr: [1e-5, 3e-5, 5e-5]

# Try different LoRA ranks
actor_rollout_ref.model.lora_rank: [16, 32, 64]

# Try different KL coefficients
algorithm.kl_ctrl.kl_coef: [0.0001, 0.001, 0.01]
```

### 2. Different Models
- `Qwen/Qwen2.5-0.5B-Instruct` (default)
- `Qwen/Qwen2.5-1.5B-Instruct` (if A100)
- `microsoft/phi-2` (2.7B, challenging)

### 3. Custom Reward Functions
Modify the reward function for:
- Code correctness (unit tests)
- Response length penalties
- Toxicity detection
- Factual accuracy

## 📊 Expected Results

After training 1 epoch on GSM8K with Qwen2.5-0.5B:

| Metric | Before Training | After Training |
|--------|----------------|----------------|
| Accuracy | ~40-50% | ~55-65% |
| Reward | ~0.0 | ~+0.2 to +0.5 |
| Training Time | - | 30-60 min (T4) |

*Note: Results vary based on hyperparameters and random seed*

## 🚀 Next Steps After Colab

Once comfortable with Colab training, consider:

1. **Local GPU Setup**: If you have NVIDIA GPU (RTX 3090, 4090, etc.)
2. **Cloud Platforms**: AWS, GCP, Azure with multi-GPU
3. **Larger Models**: Scale to 7B, 13B with proper infrastructure
4. **Production Deployment**: Use verl's FSDP/Megatron backends

## ⚠️ Important Notes

1. **Free Tier Limits**: 
   - Colab may disconnect after 12 hours
   - GPU usage has daily quotas
   - Save checkpoints frequently!

2. **Data Privacy**:
   - Don't upload sensitive data to Colab
   - Be cautious with proprietary models

3. **Cost Awareness**:
   - Colab Pro: ~$10/month
   - Colab Pro+: ~$50/month
   - Consider costs vs local GPU

## 🤝 Contributing

Found a bug or want to improve these notebooks?
1. Fork the [verl repository](https://github.com/volcengine/verl)
2. Make your changes to `colab/` folder
3. Submit a pull request

## 📝 License

These notebooks are part of the verl project and follow the same license.

---

**Happy Training in Colab! 🎉**

If you have questions, open an issue on the [verl GitHub](https://github.com/volcengine/verl/issues).
