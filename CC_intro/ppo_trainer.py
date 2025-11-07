"""
PPO (Proximal Policy Optimization) 训练器实现

核心特性:
1. Clipped surrogate objective - 限制策略更新步长
2. 多轮训练 - 每批数据可以训练多次
3. Advantage计算 - 评估动作的相对好坏
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class PPOTrainer:
    """
    PPO训练器

    实现了PPO-Clip算法，用于RLHF训练
    """

    def __init__(
        self,
        policy_model,
        ref_model,
        reward_model,
        lr=1e-5,
        clip_range=0.2,
        kl_coef=0.1,
        ppo_epochs=4,
        max_grad_norm=1.0
    ):
        """
        参数:
            policy_model: 要训练的策略模型
            ref_model: 参考模型（冻结，用于KL散度）
            reward_model: 奖励模型
            lr: 学习率
            clip_range: PPO的clip参数 ε (通常0.1-0.2)
            kl_coef: KL散度系数 β
            ppo_epochs: 每批数据训练的轮数
            max_grad_norm: 梯度裁剪的最大范数
        """
        self.policy = policy_model
        self.ref_model = ref_model
        self.reward_model = reward_model

        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.clip_range = clip_range
        self.kl_coef = kl_coef
        self.ppo_epochs = ppo_epochs
        self.max_grad_norm = max_grad_norm

        # 冻结参考模型
        for param in self.ref_model.parameters():
            param.requires_grad = False

    def compute_advantages(self, rewards, values=None):
        """
        计算优势函数 Advantage = 实际收益 - 基线

        参数:
            rewards: 奖励 [batch_size, seq_len]
            values: 价值估计（可选）[batch_size, seq_len]

        返回:
            advantages: 标准化的优势 [batch_size, seq_len]

        注意:
            这是简化版本。完整的PPO通常使用GAE (Generalized Advantage Estimation)
        """
        if values is None:
            # 简化版: 直接用rewards
            advantages = rewards
        else:
            # 标准版: rewards - baseline
            advantages = rewards - values

        # 标准化 (提高训练稳定性)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages

    def ppo_loss(
        self,
        log_probs_new,
        log_probs_old,
        advantages,
        log_probs_ref=None
    ):
        """
        计算PPO损失

        参数:
            log_probs_new: 新策略的log概率 [batch, seq_len]
            log_probs_old: 旧策略的log概率 [batch, seq_len]
            advantages: 优势函数 [batch, seq_len]
            log_probs_ref: 参考模型的log概率（用于KL惩罚）[batch, seq_len]

        返回:
            total_loss: 总损失
            metrics: 训练指标字典
        """
        # 1. 计算概率比率 ratio = π_new / π_old
        ratio = torch.exp(log_probs_new - log_probs_old)

        # 2. PPO的Clipped Surrogate Objective
        # L^CLIP = E[min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)]

        clipped_ratio = torch.clamp(
            ratio,
            1.0 - self.clip_range,
            1.0 + self.clip_range
        )

        # 取两者中较小的（保守更新）
        surrogate1 = ratio * advantages
        surrogate2 = clipped_ratio * advantages
        policy_loss = -torch.min(surrogate1, surrogate2).mean()

        # 3. KL散度惩罚（可选）
        kl_div = 0.0
        kl_penalty = 0.0

        if log_probs_ref is not None:
            kl_div = (log_probs_new - log_probs_ref).mean()
            kl_penalty = self.kl_coef * kl_div

        # 4. 总损失
        total_loss = policy_loss + kl_penalty

        # 5. 收集指标
        metrics = {
            'policy_loss': policy_loss.item(),
            'kl_div': kl_div.item() if isinstance(kl_div, torch.Tensor) else kl_div,
            'ratio_mean': ratio.mean().item(),
            'ratio_max': ratio.max().item(),
            'ratio_min': ratio.min().item(),
            'advantages_mean': advantages.mean().item(),
            'clipped_fraction': ((ratio < 1 - self.clip_range) | (ratio > 1 + self.clip_range)).float().mean().item()
        }

        return total_loss, metrics

    def train_step(self, batch):
        """
        单次训练步骤

        batch应包含:
            - queries: 输入文本 [batch_size, seq_len]
            - responses: 生成的回答 [batch_size, seq_len]
            - old_log_probs: 采样时的log概率 [batch_size, seq_len]
            - rewards: 奖励分数 [batch_size] 或 [batch_size, seq_len]

        返回:
            metrics: 训练指标
        """
        queries = batch['queries']
        responses = batch['responses']
        old_log_probs = batch['old_log_probs']
        rewards = batch['rewards']

        # 确保rewards的维度正确
        if rewards.dim() == 1:
            # [batch] -> [batch, 1] -> [batch, seq_len]
            seq_len = responses.shape[1]
            rewards = rewards.unsqueeze(1).expand(-1, seq_len)

        all_metrics = []

        # 对同一批数据训练多次（PPO的特点）
        for epoch in range(self.ppo_epochs):

            # 1. 前向传播：获取新策略的log概率
            # 注意：这里假设policy返回log概率
            # 实际使用时需要根据具体模型调整
            outputs = self.forward_policy(queries, responses)
            log_probs_new = outputs['log_probs']

            # 2. 获取参考模型的log概率（用于KL）
            with torch.no_grad():
                ref_outputs = self.forward_policy(
                    queries,
                    responses,
                    model=self.ref_model
                )
                log_probs_ref = ref_outputs['log_probs']

            # 3. 计算advantages
            advantages = self.compute_advantages(rewards)

            # 4. 计算PPO loss
            loss, metrics = self.ppo_loss(
                log_probs_new=log_probs_new,
                log_probs_old=old_log_probs,
                advantages=advantages,
                log_probs_ref=log_probs_ref
            )

            # 5. 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(),
                self.max_grad_norm
            )

            self.optimizer.step()

            # 记录指标
            metrics['epoch'] = epoch
            metrics['total_loss'] = loss.item()
            all_metrics.append(metrics)

        # 返回最后一轮的指标
        return all_metrics[-1]

    def forward_policy(self, queries, responses, model=None):
        """
        模型前向传播的辅助函数

        这个函数需要根据具体的模型实现进行调整

        参数:
            queries: 输入 [batch, seq_len]
            responses: 输出 [batch, seq_len]
            model: 使用的模型（默认为self.policy）

        返回:
            outputs: 包含log_probs等信息的字典
        """
        if model is None:
            model = self.policy

        # 这里是一个简化的示例
        # 实际使用时需要根据具体模型调整

        # 拼接输入和输出
        input_ids = torch.cat([queries, responses], dim=1)

        # 前向传播
        # outputs = model(input_ids)
        # logits = outputs.logits

        # 这里用随机值模拟
        # 实际代码应该调用真实模型
        batch_size, seq_len = responses.shape
        log_probs = torch.randn(batch_size, seq_len)

        return {
            'log_probs': log_probs
        }


# ========================================
# 示例用法
# ========================================

def example_ppo_training():
    """
    PPO训练示例
    """
    print("=" * 50)
    print("PPO训练示例")
    print("=" * 50)

    # 模拟模型（实际使用时替换为真实模型）
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)

        def forward(self, x):
            return self.linear(x)

    policy_model = DummyModel()
    ref_model = DummyModel()
    reward_model = DummyModel()

    # 创建训练器
    trainer = PPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        reward_model=reward_model,
        clip_range=0.2,
        kl_coef=0.1,
        ppo_epochs=4
    )

    # 模拟一批数据
    batch_size, seq_len = 4, 10
    batch = {
        'queries': torch.randint(0, 1000, (batch_size, seq_len)),
        'responses': torch.randint(0, 1000, (batch_size, seq_len)),
        'old_log_probs': torch.randn(batch_size, seq_len),
        'rewards': torch.randn(batch_size)
    }

    # 训练一步
    metrics = trainer.train_step(batch)

    print("\n训练指标:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    print()


def explain_ppo_clipping():
    """
    解释PPO的clipping机制
    """
    print("=" * 50)
    print("PPO Clipping机制解释")
    print("=" * 50)

    # 设置
    clip_range = 0.2

    # 不同的ratio值
    ratios = torch.tensor([0.5, 0.9, 1.0, 1.1, 2.0])
    advantages = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])  # 都是好的action

    # 计算clipped ratio
    clipped_ratios = torch.clamp(
        ratios,
        1.0 - clip_range,
        1.0 + clip_range
    )

    # 计算两种objective
    surrogate1 = ratios * advantages
    surrogate2 = clipped_ratios * advantages

    print(f"Clip范围: [{1-clip_range}, {1+clip_range}]\n")
    print("Ratio | Clipped | Surrogate1 | Surrogate2 | Min (实际使用)")
    print("-" * 65)

    for i in range(len(ratios)):
        r = ratios[i].item()
        cr = clipped_ratios[i].item()
        s1 = surrogate1[i].item()
        s2 = surrogate2[i].item()
        min_val = min(s1, s2)

        print(f"{r:5.2f} | {cr:7.2f} | {s1:10.2f} | {s2:10.2f} | {min_val:10.2f}")

    print("\n观察:")
    print("  - ratio=0.5: 减少概率，不被clip，允许大幅降低")
    print("  - ratio=2.0: 增加太多，被clip到1.2，防止过度优化")
    print("  - ratio在[0.8,1.2]内: 不被clip，正常更新")
    print()


if __name__ == "__main__":
    example_ppo_training()
    explain_ppo_clipping()
