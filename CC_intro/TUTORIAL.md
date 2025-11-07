# RLHF教程 - 详细说明

## 📖 核心概念详解

### 1. Policy (策略) 是什么？

**Policy = 模型的决策规则**

在RLHF中，policy就是语言模型本身。它定义了：
- 给定输入（prompt），应该生成什么输出（response）
- 每个可能输出的概率分布

```
数学表示: π_θ(a|s)
- π: 策略（policy）
- θ: 模型参数（weights）
- a: 动作（在LLM中是生成的token）
- s: 状态（在LLM中是输入的文本）
```

**具体例子**:
```
输入: "天气怎么样？"
策略输出概率分布:
  - "今天天气不错" → 30%
  - "让我查一下" → 40%
  - "我不知道" → 20%
  - 其他 → 10%
```

### 2. Reward (奖励) 是什么？

**Reward = 对模型输出质量的评分**

来源：
1. **奖励模型**（Reward Model）- 从人类偏好数据训练得到
2. **规则奖励** - 基于规则的评分（如长度、安全性等）

```
reward = reward_model(question, answer)
```

**训练奖励模型的过程**:
```
步骤1: 收集人类偏好
  问题: "如何做蛋糕？"
  答案A: "需要面粉、鸡蛋、糖..." ✓ (人类选择)
  答案B: "我不知道" ✗

步骤2: 训练模型预测人类偏好
  输入: (question, answer)
  输出: score (越高表示越符合人类偏好)
```

### 3. Loss (损失函数) 是什么？

**Loss = 衡量模型表现好坏的指标**

训练目标：**最小化loss**

在RLHF中：
```
目标: 最大化期望奖励
等价于: 最小化负奖励

loss = -E[reward]
```

**完整的RLHF loss**:
```
loss = -E[log π_θ(a|s) × reward(s,a)]  # policy gradient
```

### 4. KL散度的作用

**KL散度 = 衡量两个概率分布的差异**

```
KL(P||Q) = Σ P(x) log(P(x)/Q(x))
```

**在RLHF中的作用**:

防止新模型与原始模型偏离太远

```
原因:
1. 保持模型的通用能力
2. 避免过度优化导致行为异常
3. 提高训练稳定性
```

**具体实现**:
```python
# 计算新模型和参考模型的KL散度
kl = log_prob_new - log_prob_ref

# 作为惩罚项
penalized_reward = reward - β × kl
```

其中 β 控制惩罚强度：
- β 越大：越保守，模型变化越小
- β 越小：越激进，允许更大变化

---

## 🔬 两种KL使用方法详解

### 方法1: KL in Reward

**核心思想**: 修改奖励，然后用修改后的奖励训练

```python
# 步骤1: 从reward中减去KL惩罚
penalized_reward = reward - β × kl

# 步骤2: 用修改后的reward计算loss
loss = -E[log_prob × penalized_reward]

# 步骤3: 反向传播
loss.backward()
```

**优点**:
- 直观：直接惩罚偏离行为
- 奖励和KL在同一尺度

**代码示例**:
```python
def train_method1(prompts, responses):
    # 1. 获取基础奖励
    rewards = reward_model(prompts, responses)

    # 2. 计算log概率
    log_probs_new = policy(prompts, responses)
    log_probs_ref = ref_model(prompts, responses)

    # 3. 计算KL散度
    kl = log_probs_new - log_probs_ref

    # 4. ⭐ 关键：修改reward
    penalized_rewards = rewards - beta * kl

    # 5. 计算loss
    loss = -(log_probs_new * penalized_rewards).mean()

    # 6. 优化
    loss.backward()
    optimizer.step()
```

### 方法2: KL in Loss

**核心思想**: 保持reward不变，将KL作为独立的loss项

```python
# 步骤1: 用原始reward计算policy loss
policy_loss = -E[log_prob × reward]

# 步骤2: 单独计算KL loss
kl_loss = β × E[kl]

# 步骤3: 合并loss
total_loss = policy_loss + kl_loss

# 步骤4: 反向传播
total_loss.backward()
```

**优点**:
- 清晰：两个优化目标分离
- 易于调试：可以分别监控两个loss

**代码示例**:
```python
def train_method2(prompts, responses):
    # 1. 获取基础奖励
    rewards = reward_model(prompts, responses)

    # 2. 计算log概率
    log_probs_new = policy(prompts, responses)
    log_probs_ref = ref_model(prompts, responses)

    # 3. ⭐ 关键：分离两个loss

    # Loss 1: Policy loss
    policy_loss = -(log_probs_new * rewards).mean()

    # Loss 2: KL loss
    kl = (log_probs_new - log_probs_ref).mean()
    kl_loss = beta * kl

    # 4. 合并
    total_loss = policy_loss + kl_loss

    # 5. 优化
    total_loss.backward()
    optimizer.step()
```

### 数学等价性

两种方法在数学上是等价的：

```
方法1展开:
loss1 = -E[log π × (r - β·kl)]
      = -E[log π × r] + β·E[log π × kl]

方法2展开:
loss2 = -E[log π × r] + β·E[kl]

差异在于:
  方法1: β·E[log π × kl]
  方法2: β·E[kl]
```

在实践中，如果log π的期望为1（概率归一化），两者相同。

但由于：
- 数值计算精度
- 梯度流动方式
- 优化器内部状态

可能会有微小差异。

---

## 🎮 PPO算法详解

### 为什么需要PPO？

**问题**: 标准policy gradient不稳定

```
原因:
1. 每次更新可能让policy变化很大
2. 新采样的数据与旧策略不匹配
3. 训练可能崩溃
```

**PPO的解决方案**: 限制每次更新的步长

### PPO的核心机制：Clipping

**概率比率 (Probability Ratio)**:
```
ratio = π_new(a|s) / π_old(a|s)
```

**Clipped Objective**:
```
L^CLIP = min(
    ratio × Advantage,
    clip(ratio, 1-ε, 1+ε) × Advantage
)
```

**直观理解**:

```
场景1: ratio = 2.0, Advantage = +1 (好动作)
  - 不clip: loss贡献 = 2.0 × 1 = 2.0
  - clip到1.2: loss贡献 = 1.2 × 1 = 1.2 ✓ (取较小)
  - 作用: 防止过度增加好动作的概率

场景2: ratio = 0.5, Advantage = +1 (好动作)
  - 不clip: loss贡献 = 0.5 × 1 = 0.5 ✓ (取较小)
  - clip到0.8: loss贡献 = 0.8 × 1 = 0.8
  - 作用: 允许减少好动作概率（不阻止）

场景3: ratio = 2.0, Advantage = -1 (坏动作)
  - 不clip: loss贡献 = 2.0 × (-1) = -2.0 ✓ (取较小)
  - clip到1.2: loss贡献 = 1.2 × (-1) = -1.2
  - 作用: 允许大幅降低坏动作概率
```

**关键思想**:
- 对于好动作：保守增加（clip）
- 对于坏动作：积极减少（不clip）

### PPO的其他特点

1. **多轮训练**: 同一批数据可以训练多次
2. **样本效率**: 比标准PG更高效
3. **稳定性**: Clipping机制保证训练稳定

---

## 📊 实验指标解读

### 训练过程中应该关注的指标

#### 1. Reward (奖励)
```
含义: 模型输出的质量
期望: 持续上升
警告: 如果下降，说明训练出问题
```

#### 2. KL Divergence (KL散度)
```
含义: 新模型与参考模型的差异
期望: 缓慢上升，但不要太大
警告: 如果突然增大，说明模型在过度优化
典型值: 0.01 ~ 0.5
```

#### 3. Policy Loss
```
含义: 策略优化的主要损失
期望: 下降（负值变小）
```

#### 4. KL Loss (方法2)
```
含义: KL惩罚项的损失
期望: 相对稳定
```

#### 5. PPO Ratio
```
含义: 新旧策略的概率比
期望: 在[0.8, 1.2]附近（假设ε=0.2）
警告: 如果经常触及边界，说明更新太激进
```

#### 6. Clipped Fraction (PPO)
```
含义: 被clip的样本比例
期望: 10% ~ 30%
警告: 如果太高（>50%），说明clip太紧或学习率太大
```

---

## 🛠️ 实践建议

### 超参数设置

```python
# KL系数 β
beta = 0.1          # 标准值
                    # 如果模型偏离太快，增大到0.2-0.5
                    # 如果模型变化太慢，减小到0.01-0.05

# PPO clip范围 ε
clip_range = 0.2    # 标准值 (InstructGPT使用)
                    # 更保守: 0.1
                    # 更激进: 0.3

# PPO训练轮数
ppo_epochs = 4      # 标准值
                    # 样本少时: 增加到8-10
                    # 样本多时: 减少到2-3

# 学习率
lr = 1e-5          # 对于大模型
lr = 1e-4          # 对于小模型
```

### 训练流程建议

```python
1. 准备阶段:
   - 训练SFT模型（监督微调）
   - 训练Reward模型
   - 保存SFT模型作为reference

2. RLHF训练:
   for epoch in range(num_epochs):
       # 生成样本
       responses = policy.generate(prompts)

       # 计算奖励
       rewards = reward_model(prompts, responses)

       # PPO更新
       for _ in range(ppo_epochs):
           update_policy(...)

       # 监控指标
       log_metrics(...)

3. 评估:
   - 在held-out集上测试
   - 人工评估生成质量
   - 检查KL散度
```

### 常见问题

#### Q1: 两种方法该选哪个？

**A**: 在大多数情况下，两种方法效果相似。建议：
- 方法1 (KL in Reward): 更直观，适合初学者
- 方法2 (KL in Loss): 更清晰，易于调试

#### Q2: β 该如何设置？

**A**:
- 从0.1开始
- 如果KL散度增长太快（>1.0），增大β
- 如果reward增长太慢，减小β
- 通常在[0.01, 0.5]范围内

#### Q3: 为什么我的训练不稳定？

**A**: 可能原因：
1. 学习率太大 → 减小学习率
2. β太小 → 增大KL系数
3. Clip range太大 → 减小到0.1
4. Batch size太小 → 增大batch size

#### Q4: KL散度一直为0怎么办？

**A**:
- 检查reference model是否正确加载
- 确保reference model被冻结
- 可能是刚开始训练，继续观察

---

## 📚 参考资源

### 论文
- **InstructGPT**: [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- **PPO**: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- **RLHF Survey**: [A Survey of Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2312.14925)

### 代码库
- **trl**: Hugging Face的RLHF库
- **OpenAI Spinning Up**: RL教程和实现
- **DeepSpeed-Chat**: 微软的RLHF实现

### 相关概念
- **Advantage Function**: 衡量动作相对于平均的好坏
- **GAE (Generalized Advantage Estimation)**: 更好的advantage计算方法
- **Value Function**: 预测状态的期望回报
- **Actor-Critic**: 同时学习policy和value的方法

---

## 🎯 学习路径建议

### 初学者 (1-2周)
1. 理解基本概念：Policy, Reward, Loss
2. 理解KL散度的作用
3. 运行简单示例
4. 理解两种方法的区别

### 进阶 (2-4周)
1. 深入学习PPO算法
2. 理解Advantage计算
3. 实现完整的RLHF流程
4. 在小数据集上实验

### 高级 (1-2个月)
1. 在真实模型上应用RLHF
2. 调优超参数
3. 实现各种RLHF变体（DPO, RRHF等）
4. 研究最新论文

---

## 💡 实用技巧

### 调试技巧

```python
# 1. 检查梯度
for name, param in policy.named_parameters():
    if param.grad is not None:
        print(f"{name}: {param.grad.norm()}")

# 2. 监控KL散度
if kl_div > 1.0:
    print("WARNING: KL divergence too large!")

# 3. 可视化reward分布
plt.hist(rewards.cpu().numpy())
plt.show()

# 4. 检查生成的样本
for i in range(5):
    print(f"Prompt: {prompts[i]}")
    print(f"Response: {responses[i]}")
    print(f"Reward: {rewards[i]:.3f}")
    print()
```

### 性能优化

```python
# 1. 使用混合精度训练
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

# 2. 冻结reference model
for param in ref_model.parameters():
    param.requires_grad = False

# 3. 使用gradient checkpointing
policy.gradient_checkpointing_enable()

# 4. 批量计算KL散度
kl = compute_kl_in_batches(log_probs_new, log_probs_ref)
```

---

好了！这个教程应该能帮助你全面理解RLHF的核心概念和实现细节。

**下一步**:
1. 运行 `example_usage.py` 查看完整示例
2. 阅读各个模块的代码实现
3. 在你自己的数据上尝试
4. 参考verl代码库的真实实现

祝学习愉快！🚀
