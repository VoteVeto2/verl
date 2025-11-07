"""
KL散度的各种实现

包含:
1. 基础KL散度计算
2. 针对语言模型的高效实现
3. 在RLHF中的应用示例
"""

import torch
import torch.nn.functional as F


def kl_divergence_basic(log_probs_new, log_probs_ref):
    """
    基础KL散度计算: KL(new || ref)

    参数:
        log_probs_new: 新模型的log概率 [batch_size, seq_len, vocab_size]
        log_probs_ref: 参考模型的log概率 [batch_size, seq_len, vocab_size]

    返回:
        kl: KL散度 [batch_size, seq_len]

    公式:
        KL(P||Q) = Σ P(x) * log(P(x) / Q(x))
                 = Σ P(x) * (log P(x) - log Q(x))
    """
    # 方法1: 使用完整公式
    probs_new = torch.exp(log_probs_new)
    kl = probs_new * (log_probs_new - log_probs_ref)
    kl = kl.sum(dim=-1)  # 对vocabulary维度求和

    return kl


def kl_divergence_efficient(logits_new, logits_ref, labels):
    """
    高效的KL散度计算（只计算实际生成的token）

    参数:
        logits_new: [batch, seq_len, vocab]
        logits_ref: [batch, seq_len, vocab]
        labels: [batch, seq_len] - 实际生成的token ids

    返回:
        kl_approx: 近似KL散度 [batch, seq_len]

    注意:
        这是一个简化版本，只计算实际生成token的KL
        完整版需要对整个vocabulary求和
    """
    # 计算log概率
    log_probs_new = F.log_softmax(logits_new, dim=-1)
    log_probs_ref = F.log_softmax(logits_ref, dim=-1)

    # 只取实际生成的token的概率
    batch_size, seq_len = labels.shape
    indices = labels.unsqueeze(-1)  # [batch, seq, 1]

    log_p_new = torch.gather(log_probs_new, dim=-1, index=indices).squeeze(-1)
    log_p_ref = torch.gather(log_probs_ref, dim=-1, index=indices).squeeze(-1)

    # KL散度近似: log(p_new / p_ref)
    kl_approx = log_p_new - log_p_ref

    return kl_approx


def kl_divergence_forward(log_probs, log_probs_ref):
    """
    前向KL散度: KL(policy || reference)

    用于惩罚新策略偏离参考策略
    """
    return (log_probs - log_probs_ref).mean()


def kl_divergence_reverse(log_probs, log_probs_ref):
    """
    反向KL散度: KL(reference || policy)

    不常用于RLHF，但在某些变体中可能用到
    """
    return (log_probs_ref - log_probs).mean()


def compute_kl_penalized_reward(
    rewards,
    log_probs_new,
    log_probs_ref,
    beta=0.1
):
    """
    方法1: 计算KL惩罚后的奖励

    参数:
        rewards: 原始奖励 [batch, seq_len] 或 [batch]
        log_probs_new: 新策略的log概率 [batch, seq_len]
        log_probs_ref: 参考策略的log概率 [batch, seq_len]
        beta: KL系数（控制偏离惩罚的强度）

    返回:
        penalized_rewards: 惩罚后的奖励

    公式:
        r' = r - β * KL(π_θ || π_ref)
    """
    # 计算KL散度
    kl = log_probs_new - log_probs_ref  # 简化版

    # 如果rewards是[batch]维度，需要扩展
    if rewards.dim() == 1 and kl.dim() == 2:
        rewards = rewards.unsqueeze(1).expand_as(kl)

    # 从reward中减去KL惩罚
    penalized_rewards = rewards - beta * kl

    return penalized_rewards


def compute_kl_loss(log_probs_new, log_probs_ref, beta=0.1):
    """
    方法2: 计算KL正则化损失

    参数:
        log_probs_new: 新策略的log概率 [batch, seq_len]
        log_probs_ref: 参考策略的log概率 [batch, seq_len]
        beta: KL系数

    返回:
        kl_loss: KL正则化损失（标量）

    公式:
        L_KL = β * E[KL(π_θ || π_ref)]
    """
    kl = (log_probs_new - log_probs_ref).mean()
    kl_loss = beta * kl

    return kl_loss


# ========================================
# 示例和测试
# ========================================

def example_discrete_kl():
    """
    离散分布的KL散度示例
    """
    print("=" * 50)
    print("离散分布KL散度示例")
    print("=" * 50)

    # 原始模型分布
    probs_ref = torch.tensor([0.5, 0.3, 0.2])
    # 新模型分布
    probs_new = torch.tensor([0.7, 0.2, 0.1])

    # 计算KL散度
    log_probs_ref = torch.log(probs_ref)
    log_probs_new = torch.log(probs_new)

    # KL(new || ref)
    kl = (probs_new * (log_probs_new - log_probs_ref)).sum()

    print(f"参考分布: {probs_ref}")
    print(f"新分布: {probs_new}")
    print(f"KL散度: {kl.item():.4f}")
    print()


def example_language_model_kl():
    """
    语言模型中的KL散度示例
    """
    print("=" * 50)
    print("语言模型KL散度示例")
    print("=" * 50)

    batch_size, seq_len, vocab_size = 2, 5, 1000

    # 模拟logits
    logits_new = torch.randn(batch_size, seq_len, vocab_size)
    logits_ref = torch.randn(batch_size, seq_len, vocab_size)

    # 计算log概率
    log_probs_new = F.log_softmax(logits_new, dim=-1)
    log_probs_ref = F.log_softmax(logits_ref, dim=-1)

    # 计算完整KL散度
    kl = kl_divergence_basic(log_probs_new, log_probs_ref)

    print(f"输入shape: [batch={batch_size}, seq={seq_len}, vocab={vocab_size}]")
    print(f"KL散度shape: {kl.shape}")
    print(f"平均KL散度: {kl.mean().item():.4f}")
    print(f"每个位置的KL:\n{kl}")
    print()


def example_kl_methods_comparison():
    """
    比较两种KL使用方法
    """
    print("=" * 50)
    print("两种KL方法对比")
    print("=" * 50)

    # 模拟数据
    batch_size, seq_len = 4, 10
    rewards = torch.randn(batch_size, seq_len)
    log_probs_new = torch.randn(batch_size, seq_len)
    log_probs_ref = torch.randn(batch_size, seq_len)
    beta = 0.1

    # 方法1: KL in reward
    penalized_rewards = compute_kl_penalized_reward(
        rewards, log_probs_new, log_probs_ref, beta
    )
    loss1 = -(log_probs_new * penalized_rewards).mean()

    # 方法2: KL in loss
    policy_loss = -(log_probs_new * rewards).mean()
    kl_loss = compute_kl_loss(log_probs_new, log_probs_ref, beta)
    loss2 = policy_loss + kl_loss

    print(f"方法1 (KL in reward):")
    print(f"  原始奖励均值: {rewards.mean().item():.4f}")
    print(f"  惩罚后奖励均值: {penalized_rewards.mean().item():.4f}")
    print(f"  最终loss: {loss1.item():.4f}")
    print()

    print(f"方法2 (KL in loss):")
    print(f"  Policy loss: {policy_loss.item():.4f}")
    print(f"  KL loss: {kl_loss.item():.4f}")
    print(f"  总loss: {loss2.item():.4f}")
    print()

    print(f"两种方法的loss差异: {abs(loss1.item() - loss2.item()):.6f}")
    print()


if __name__ == "__main__":
    # 运行所有示例
    example_discrete_kl()
    example_language_model_kl()
    example_kl_methods_comparison()
