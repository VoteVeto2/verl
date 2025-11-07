# 🚀 快速开始指南

## 5分钟快速了解

### 这个项目是什么？

这是一个**RLHF (Reinforcement Learning from Human Feedback)** 教程项目，重点讲解：

1. ✅ **核心概念**: Policy、Reward、Loss、KL散度
2. ✅ **PPO算法**: Proximal Policy Optimization的完整实现
3. ✅ **两种KL方法**: 在RLHF中使用KL散度的两种方式及其对比

### 最关键的知识点

#### KL散度的两种使用方法

**方法1: KL in Reward** (把KL加在奖励上)
```python
penalized_reward = reward - β × kl
loss = -(log_prob × penalized_reward).mean()
```

**方法2: KL in Loss** (把KL作为独立loss项)
```python
policy_loss = -(log_prob × reward).mean()
kl_loss = β × kl
total_loss = policy_loss + kl_loss
```

**核心差异**:
- 数学上等价
- 实现方式不同
- 梯度流动略有差异

---

## 30秒快速查看

```bash
# 1. 查看文件结构
ls CC_intro/

# 输出:
# README.md              - 项目概览
# TUTORIAL.md            - 详细教程
# CONCEPTS.md            - 可视化图表
# INDEX.md               - 完整索引
# QUICKSTART.md          - 本文件
# kl_divergence.py       - KL散度实现
# ppo_trainer.py         - PPO实现
# rlhf_trainer.py        - RLHF实现
# experiment_comparer.py - 实验对比
# example_usage.py       - 使用示例
```

---

## 3分钟核心代码

### 1. KL散度计算

```python
# 基础KL散度
kl = (probs_new * (log_probs_new - log_probs_ref)).sum(dim=-1)

# 简化版（常用）
kl = log_probs_new - log_probs_ref
```

### 2. 方法1实现

```python
# 修改reward
penalized_reward = reward - beta * kl

# 计算loss
loss = -(log_prob * penalized_reward).mean()

# 优化
loss.backward()
optimizer.step()
```

### 3. 方法2实现

```python
# 分离两个loss
policy_loss = -(log_prob * reward).mean()
kl_loss = beta * (log_prob_new - log_prob_ref).mean()

# 合并
total_loss = policy_loss + kl_loss

# 优化
total_loss.backward()
optimizer.step()
```

### 4. PPO核心机制

```python
# 计算ratio
ratio = torch.exp(log_prob_new - log_prob_old)

# Clipping
clipped_ratio = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)

# 取较小值（保守更新）
loss = -torch.min(
    ratio * advantage,
    clipped_ratio * advantage
).mean()
```

---

## 10分钟理解全貌

### 步骤1: 看图（2分钟）

打开 `CONCEPTS.md`，快速浏览：
- 整体流程图
- 两种方法对比图
- PPO clipping机制图

### 步骤2: 读核心概念（5分钟）

打开 `TUTORIAL.md`，阅读：
- 1. Policy是什么
- 2. Reward是什么
- 3. Loss是什么
- 4. KL散度的作用

### 步骤3: 看代码（3分钟）

打开 `kl_divergence.py`，找到这两个函数：
- `compute_kl_penalized_reward()` - 方法1
- `compute_kl_loss()` - 方法2

对比它们的实现。

---

## 30分钟动手实践

### 准备环境

```bash
# 1. 进入目录
cd CC_intro

# 2. 安装依赖（如果有PyTorch环境）
pip install -r requirements.txt

# 如果没有PyTorch，只阅读代码即可
```

### 运行示例

```bash
# 运行KL散度示例
python kl_divergence.py

# 运行PPO示例
python ppo_trainer.py

# 运行完整示例
python example_usage.py
```

### 阅读代码

按照这个顺序阅读代码：

1. **kl_divergence.py** (10分钟)
   - 从简单的KL计算开始
   - 理解两种方法的代码差异

2. **rlhf_trainer.py** (15分钟)
   - 找到 `train_step_method1()`
   - 找到 `train_step_method2()`
   - 对比两者的实现

3. **ppo_trainer.py** (可选，5分钟)
   - 理解PPO的clipping机制
   - 看懂如何限制更新步长

---

## 常见问题速查

### Q: 两种方法哪个更好？

A: 在数学上等价，实践中效果相似。
- 方法1 (KL in Reward): 更直观
- 方法2 (KL in Loss): 更清晰，易调试

推荐：初学者用方法1，有经验用方法2

### Q: β (KL系数) 该设多少？

A: 推荐从 **0.1** 开始
- 如果模型变化太快 → 增大到 0.2-0.5
- 如果模型变化太慢 → 减小到 0.01-0.05

### Q: 如何判断训练是否正常？

A: 观察这些指标：
- ✅ Reward 持续上升
- ✅ KL散度 缓慢增加但不要太大（< 1.0）
- ✅ Loss 下降
- ⚠️ 如果KL突然变大 → 增大β
- ⚠️ 如果Reward下降 → 减小学习率

### Q: 我不需要运行代码，只想理解概念

A: 完美！这个项目就是为此设计的：
1. 阅读 `CONCEPTS.md` - 看图理解
2. 阅读 `TUTORIAL.md` - 深入概念
3. 浏览代码 - 看具体实现

不需要实际运行！

### Q: 我想应用到实际项目

A: 参考这个流程：
1. 阅读 `TUTORIAL.md` 的"实践建议"部分
2. 查看 `rlhf_trainer.py` 的实现
3. 根据你的模型调整代码
4. 从小数据集开始实验
5. 参考verl主项目的完整实现

---

## 下一步该做什么？

### 如果你想深入理解概念
→ 阅读 `TUTORIAL.md`

### 如果你喜欢看图
→ 阅读 `CONCEPTS.md`

### 如果你想找某个具体内容
→ 阅读 `INDEX.md`

### 如果你想看完整实现
→ 阅读 `rlhf_trainer.py` 和 `ppo_trainer.py`

### 如果你想运行实验
→ 运行 `example_usage.py`

---

## 核心公式速查

```python
# KL散度
KL(P||Q) = Σ P(x) log(P(x)/Q(x))

# 方法1
loss = -E[log π × (r - β·KL)]

# 方法2
loss = -E[log π × r] + β·E[KL]

# PPO
L = min(ratio×A, clip(ratio, 1-ε, 1+ε)×A)
```

## 推荐超参数

```python
beta = 0.1           # KL系数
epsilon = 0.2        # PPO clip范围
lr = 1e-5           # 学习率
ppo_epochs = 4      # PPO训练轮数
```

---

## 文档导航

| 文档 | 用途 | 时间 |
|------|------|------|
| **QUICKSTART.md** | 👈 你在这里 | 5分钟 |
| **README.md** | 项目概览 | 5分钟 |
| **CONCEPTS.md** | 可视化图表 | 30分钟 |
| **TUTORIAL.md** | 详细教程 | 60分钟 |
| **INDEX.md** | 完整索引 | 参考 |

---

## 学习路径建议

```
快速路径 (1小时):
  QUICKSTART.md → CONCEPTS.md → 浏览代码

标准路径 (3小时):
  README.md → TUTORIAL.md → 细读代码 → 运行示例

深度路径 (1天):
  阅读全部文档 → 细读所有代码 → 运行实验 → 修改尝试
```

---

**开始探索吧！** 🎓

任何疑问，查看 `INDEX.md` 的"按需查询指南"部分。

Happy Learning! 🚀
