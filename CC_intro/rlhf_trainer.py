"""
RLHF训练器 - 支持两种KL散度使用方法

方法1: KL散度加在reward上
方法2: KL散度作为独立的loss项
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class RLHFTrainer:
    """
    支持两种KL散度使用方式的RLHF训练器

    两种方法在数学上等价，但实现细节不同
    """

    def __init__(
        self,
        policy_model,
        ref_model,
        reward_model=None,
        kl_method='in_reward',  # 'in_reward' 或 'in_loss'
        beta=0.1,               # KL系数
        lr=1e-5,
        gamma=0.99,             # 折扣因子
        max_grad_norm=1.0
    ):
        """
        参数:
            policy_model: 要训练的策略模型
            ref_model: 参考模型（通常是初始的SFT模型）
            reward_model: 奖励模型（可选，如果没有则使用人工奖励）
            kl_method: 'in_reward' 或 'in_loss'
            beta: KL散度系数（控制偏离惩罚强度）
            lr: 学习率
            gamma: 折扣因子（用于计算累积奖励）
            max_grad_norm: 梯度裁剪阈值
        """
        self.policy = policy_model
        self.ref_model = ref_model
        self.reward_model = reward_model
        self.kl_method = kl_method
        self.beta = beta
        self.gamma = gamma
        self.max_grad_norm = max_grad_norm

        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # 冻结参考模型
        for param in self.ref_model.parameters():
            param.requires_grad = False

        # 如果有奖励模型，也冻结它
        if self.reward_model is not None:
            for param in self.reward_model.parameters():
                param.requires_grad = False

    def compute_rewards(self, prompts, responses):
        """
        计算奖励

        参数:
            prompts: 输入提示 [batch_size, prompt_len]
            responses: 生成的回答 [batch_size, response_len]

        返回:
            rewards: 奖励分数 [batch_size]
        """
        if self.reward_model is None:
            # 如果没有奖励模型，返回随机奖励（仅用于演示）
            return torch.randn(prompts.shape[0])

        with torch.no_grad():
            # 这里需要根据实际的reward model实现
            # 通常是: reward = reward_model(prompt + response)
            rewards = self.reward_model(prompts, responses)

        return rewards

    def compute_log_probs(self, model, input_ids, labels):
        """
        计算log概率

        参数:
            model: 使用的模型
            input_ids: 输入token ids [batch, seq_len]
            labels: 目标token ids [batch, seq_len]

        返回:
            log_probs: log概率 [batch, seq_len]
        """
        # 这是一个简化实现
        # 实际使用时需要根据具体模型调整

        # 示例：对于因果语言模型
        # outputs = model(input_ids)
        # logits = outputs.logits
        # log_probs = F.log_softmax(logits, dim=-1)
        # selected_log_probs = torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)

        # 这里用随机值模拟
        batch_size, seq_len = labels.shape
        log_probs = torch.randn(batch_size, seq_len, requires_grad=True)

        return log_probs

    def train_step_method1(
        self,
        prompts: torch.Tensor,
        responses: torch.Tensor
    ) -> Dict[str, float]:
        """
        方法1: KL散度加在reward上

        伪代码:
            1. 计算base reward
            2. 计算KL散度
            3. penalized_reward = reward - β * KL
            4. loss = -E[log π * penalized_reward]

        参数:
            prompts: 输入 [batch, prompt_len]
            responses: 输出 [batch, response_len]

        返回:
            metrics: 训练指标字典
        """
        self.policy.train()

        # 1. 计算基础奖励
        base_rewards = self.compute_rewards(prompts, responses)

        # 2. 计算新策略的log概率
        log_probs_new = self.compute_log_probs(
            self.policy,
            prompts,
            responses
        )

        # 3. 计算参考模型的log概率
        with torch.no_grad():
            log_probs_ref = self.compute_log_probs(
                self.ref_model,
                prompts,
                responses
            )

        # 4. 计算KL散度 (每个token)
        kl_div = log_probs_new - log_probs_ref

        # 5. ⭐ 关键: 从reward中减去KL惩罚
        # 如果rewards是[batch]，需要扩展到[batch, seq_len]
        if base_rewards.dim() == 1:
            base_rewards = base_rewards.unsqueeze(1).expand_as(kl_div)

        penalized_rewards = base_rewards - self.beta * kl_div

        # 6. 计算policy loss (用惩罚后的reward)
        advantages = penalized_rewards  # 简化版，完整版需要baseline
        loss = -(log_probs_new * advantages).mean()

        # 7. 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # 8. 记录指标
        metrics = {
            'loss': loss.item(),
            'base_reward': base_rewards.mean().item(),
            'kl_div': kl_div.mean().item(),
            'penalized_reward': penalized_rewards.mean().item(),
            'kl_penalty': (self.beta * kl_div).mean().item()
        }

        return metrics

    def train_step_method2(
        self,
        prompts: torch.Tensor,
        responses: torch.Tensor
    ) -> Dict[str, float]:
        """
        方法2: KL散度作为独立的loss项

        伪代码:
            1. 计算base reward
            2. policy_loss = -E[log π * reward]
            3. kl_loss = β * E[KL]
            4. total_loss = policy_loss + kl_loss

        参数:
            prompts: 输入 [batch, prompt_len]
            responses: 输出 [batch, response_len]

        返回:
            metrics: 训练指标字典
        """
        self.policy.train()

        # 1. 计算基础奖励
        base_rewards = self.compute_rewards(prompts, responses)

        # 2. 计算新策略的log概率
        log_probs_new = self.compute_log_probs(
            self.policy,
            prompts,
            responses
        )

        # 3. 计算参考模型的log概率
        with torch.no_grad():
            log_probs_ref = self.compute_log_probs(
                self.ref_model,
                prompts,
                responses
            )

        # 4. ⭐ 关键: 分离两个loss

        # Loss 1: Policy loss (用原始reward)
        if base_rewards.dim() == 1:
            base_rewards_expanded = base_rewards.unsqueeze(1).expand_as(log_probs_new)
        else:
            base_rewards_expanded = base_rewards

        advantages = base_rewards_expanded  # 简化版
        policy_loss = -(log_probs_new * advantages).mean()

        # Loss 2: KL regularization loss
        kl_div = (log_probs_new - log_probs_ref).mean()
        kl_loss = self.beta * kl_div

        # 5. ⭐ 总loss = 两者相加
        total_loss = policy_loss + kl_loss

        # 6. 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # 7. 记录指标
        metrics = {
            'total_loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'kl_loss': kl_loss.item(),
            'base_reward': base_rewards.mean().item(),
            'kl_div': kl_div.item()
        }

        return metrics

    def train_step(
        self,
        prompts: torch.Tensor,
        responses: torch.Tensor
    ) -> Dict[str, float]:
        """
        统一的训练接口，根据kl_method选择方法
        """
        if self.kl_method == 'in_reward':
            return self.train_step_method1(prompts, responses)
        elif self.kl_method == 'in_loss':
            return self.train_step_method2(prompts, responses)
        else:
            raise ValueError(f"Unknown kl_method: {self.kl_method}")

    def train_epoch(self, dataloader):
        """
        训练一个epoch

        参数:
            dataloader: 数据加载器，每个batch包含 'prompts' 和 'responses'

        返回:
            avg_metrics: 平均指标
        """
        all_metrics = []

        for batch_idx, batch in enumerate(dataloader):
            prompts = batch['prompts']
            responses = batch['responses']

            metrics = self.train_step(prompts, responses)
            all_metrics.append(metrics)

            # 打印进度
            if batch_idx % 10 == 0:
                print(f"Batch {batch_idx}: {metrics}")

        # 计算平均指标
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)

        return avg_metrics


# ========================================
# 示例代码
# ========================================

def create_dummy_models():
    """创建模拟模型用于演示"""
    class DummyLanguageModel(nn.Module):
        def __init__(self, vocab_size=1000, hidden_size=128):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size)

        def forward(self, input_ids):
            hidden = self.embedding(input_ids)
            logits = self.lm_head(hidden)
            return logits

    class DummyRewardModel(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, prompts, responses):
            # 返回随机奖励
            batch_size = prompts.shape[0]
            return torch.randn(batch_size)

    policy = DummyLanguageModel()
    ref = DummyLanguageModel()
    reward = DummyRewardModel()

    # 参考模型使用policy的初始权重
    ref.load_state_dict(policy.state_dict())

    return policy, ref, reward


def example_compare_methods():
    """
    比较两种方法的示例
    """
    print("=" * 60)
    print("比较两种KL使用方法")
    print("=" * 60)

    # 创建模型
    policy1, ref1, reward1 = create_dummy_models()
    policy2, ref2, reward2 = create_dummy_models()

    # 确保两个policy有相同的初始权重
    policy2.load_state_dict(policy1.state_dict())

    # 方法1训练器
    trainer1 = RLHFTrainer(
        policy_model=policy1,
        ref_model=ref1,
        reward_model=reward1,
        kl_method='in_reward',
        beta=0.1
    )

    # 方法2训练器
    trainer2 = RLHFTrainer(
        policy_model=policy2,
        ref_model=ref2,
        reward_model=reward2,
        kl_method='in_loss',
        beta=0.1
    )

    # 创建相同的模拟数据
    batch_size, prompt_len, response_len = 4, 10, 20
    prompts = torch.randint(0, 1000, (batch_size, prompt_len))
    responses = torch.randint(0, 1000, (batch_size, response_len))

    print("\n方法1 (KL in Reward):")
    print("-" * 60)
    metrics1 = trainer1.train_step(prompts, responses)
    for key, value in metrics1.items():
        print(f"  {key}: {value:.4f}")

    print("\n方法2 (KL in Loss):")
    print("-" * 60)
    metrics2 = trainer2.train_step(prompts, responses)
    for key, value in metrics2.items():
        print(f"  {key}: {value:.4f}")

    print("\n" + "=" * 60)
    print("分析:")
    print("=" * 60)
    print("虽然两种方法数学上等价，但由于:")
    print("  1. 随机初始化不同")
    print("  2. 梯度计算的数值精度")
    print("  3. 优化器的内部状态")
    print("实际结果可能略有差异。")
    print("\n在真实训练中，两种方法应该收敛到相似的结果。")


if __name__ == "__main__":
    example_compare_methods()
