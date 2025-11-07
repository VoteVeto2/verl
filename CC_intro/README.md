# RLHF 教程示例代码

这个文件夹包含了 RLHF (Reinforcement Learning from Human Feedback) 的核心概念和实现。

## 📚 内容概览

1. **基础概念**
   - Policy (策略): 决策规则
   - Reward (奖励): 对结果的评价
   - Loss (损失): 优化的目标函数

2. **KL散度**
   - 数学公式和直观理解
   - PyTorch 实现
   - 在 RLHF 中的应用

3. **PPO算法**
   - Proximal Policy Optimization
   - Clipping 机制
   - 完整实现

4. **两种KL散度使用方法**
   - 方法1: KL散度加在reward上
   - 方法2: KL散度作为独立的loss项

## 📁 文件结构

```
CC_intro/
├── README.md                  # 本文件
├── kl_divergence.py          # KL散度的各种实现
├── ppo_trainer.py            # PPO训练器实现
├── rlhf_trainer.py           # RLHF训练器（两种方法）
├── experiment_comparer.py    # 实验对比框架
└── example_usage.py          # 使用示例
```

## 🚀 快速开始

```bash
# 安装依赖
pip install torch transformers matplotlib

# 运行示例
python example_usage.py
```

## 📖 核心概念

### Policy (策略)

策略就是模型本身，定义了在给定输入下生成输出的概率分布：

```
π_θ(a|s) = 在状态s下，选择动作a的概率
```

### Reward (奖励)

奖励模型评价生成结果的质量：

```
reward = reward_model(question, answer)
```

### KL散度

衡量新策略与参考策略的差异：

```
KL(π_θ || π_ref) = Σ π_θ(a|s) log(π_θ(a|s) / π_ref(a|s))
```

## 🔬 两种方法对比

### 方法1: KL in Reward

```python
penalized_reward = reward - beta * kl
loss = -(log_prob * penalized_reward).mean()
```

### 方法2: KL in Loss

```python
policy_loss = -(log_prob * reward).mean()
kl_loss = beta * kl
total_loss = policy_loss + kl_loss
```

## 📊 理论等价性

从数学上讲，这两种方法是等价的：

```
方法1: E[log π_θ * (r - β·kl)]
     = E[log π_θ * r] - β·E[log π_θ * kl]

方法2: E[log π_θ * r] + β·E[kl]
```

但在实践中可能有细微差异（梯度流动、数值稳定性等）。

## 📝 参考文献

- [InstructGPT Paper](https://arxiv.org/abs/2203.02155)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [RLHF Survey](https://arxiv.org/abs/2203.02155)
