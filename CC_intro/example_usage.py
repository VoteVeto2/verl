"""
完整使用示例

展示如何使用这个RLHF教程代码库
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 导入我们实现的模块
from kl_divergence import (
    kl_divergence_basic,
    compute_kl_penalized_reward,
    compute_kl_loss,
    example_discrete_kl,
    example_language_model_kl,
    example_kl_methods_comparison
)

from ppo_trainer import (
    PPOTrainer,
    explain_ppo_clipping
)

from rlhf_trainer import RLHFTrainer

from experiment_comparer import (
    ExperimentComparer,
    DummyRLHFDataset
)


def demo_kl_divergence():
    """
    演示KL散度的各种用法
    """
    print("\n" + "🔵" * 30)
    print("演示 1: KL散度基础")
    print("🔵" * 30 + "\n")

    # 运行内置示例
    example_discrete_kl()
    example_language_model_kl()
    example_kl_methods_comparison()


def demo_ppo():
    """
    演示PPO算法
    """
    print("\n" + "🟢" * 30)
    print("演示 2: PPO算法")
    print("🟢" * 30 + "\n")

    # PPO clipping机制的解释
    explain_ppo_clipping()

    # 创建简单的模型
    class SimpleModel(nn.Module):
        def __init__(self, vocab_size=1000, hidden_size=128):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size)

        def forward(self, x):
            h = self.embedding(x)
            return self.lm_head(h)

    policy = SimpleModel()
    ref = SimpleModel()
    ref.load_state_dict(policy.state_dict())

    # 创建PPO训练器
    ppo_trainer = PPOTrainer(
        policy_model=policy,
        ref_model=ref,
        reward_model=None,
        clip_range=0.2,
        kl_coef=0.1,
        ppo_epochs=4
    )

    print("✅ PPO训练器创建成功")
    print(f"  - Clip范围: {ppo_trainer.clip_range}")
    print(f"  - KL系数: {ppo_trainer.kl_coef}")
    print(f"  - PPO轮数: {ppo_trainer.ppo_epochs}")


def demo_rlhf_methods():
    """
    演示RLHF的两种方法
    """
    print("\n" + "🟡" * 30)
    print("演示 3: RLHF两种方法对比")
    print("🟡" * 30 + "\n")

    # 创建模型
    class SimpleModel(nn.Module):
        def __init__(self, vocab_size=1000, hidden_size=128):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size)

    # 方法1
    print("创建方法1训练器 (KL in Reward)...")
    policy1 = SimpleModel()
    ref1 = SimpleModel()
    ref1.load_state_dict(policy1.state_dict())

    trainer1 = RLHFTrainer(
        policy_model=policy1,
        ref_model=ref1,
        reward_model=None,
        kl_method='in_reward',
        beta=0.1
    )

    # 方法2
    print("创建方法2训练器 (KL in Loss)...")
    policy2 = SimpleModel()
    ref2 = SimpleModel()
    ref2.load_state_dict(policy2.state_dict())

    trainer2 = RLHFTrainer(
        policy_model=policy2,
        ref_model=ref2,
        reward_model=None,
        kl_method='in_loss',
        beta=0.1
    )

    # 创建测试数据
    batch_size = 4
    prompts = torch.randint(0, 1000, (batch_size, 10))
    responses = torch.randint(0, 1000, (batch_size, 20))

    # 训练一步
    print("\n训练方法1...")
    metrics1 = trainer1.train_step(prompts, responses)
    print("方法1指标:")
    for k, v in metrics1.items():
        print(f"  {k}: {v:.4f}")

    print("\n训练方法2...")
    metrics2 = trainer2.train_step(prompts, responses)
    print("方法2指标:")
    for k, v in metrics2.items():
        print(f"  {k}: {v:.4f}")


def demo_full_experiment():
    """
    演示完整的实验对比
    """
    print("\n" + "🔴" * 30)
    print("演示 4: 完整实验对比")
    print("🔴" * 30 + "\n")

    # 创建模型
    class SimpleModel(nn.Module):
        def __init__(self, vocab_size=1000, hidden_size=64):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size)

    # 创建两组独立的模型
    policy1 = SimpleModel()
    ref1 = SimpleModel()
    ref1.load_state_dict(policy1.state_dict())

    policy2 = SimpleModel()
    policy2.load_state_dict(policy1.state_dict())  # 相同初始化
    ref2 = SimpleModel()
    ref2.load_state_dict(policy1.state_dict())

    # 创建训练器
    trainer1 = RLHFTrainer(
        policy_model=policy1,
        ref_model=ref1,
        kl_method='in_reward',
        beta=0.1,
        lr=1e-3
    )

    trainer2 = RLHFTrainer(
        policy_model=policy2,
        ref_model=ref2,
        kl_method='in_loss',
        beta=0.1,
        lr=1e-3
    )

    # 创建数据集
    print("创建数据集...")
    dataset = DummyRLHFDataset(num_samples=40, prompt_len=10, response_len=20)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 运行实验
    print("开始实验...")
    comparer = ExperimentComparer(save_dir='./CC_intro/experiments')
    comparer.run_comparison(
        trainer1,
        trainer2,
        dataloader,
        num_epochs=3,
        verbose=True
    )

    # 保存结果
    print("\n保存结果...")
    comparer.plot_results()
    comparer.save_results()
    comparer.print_summary()


def main():
    """
    主函数 - 运行所有演示
    """
    print("="*60)
    print("RLHF教程 - 完整示例")
    print("="*60)
    print("\n本示例将演示:")
    print("  1. KL散度的计算和使用")
    print("  2. PPO算法的核心机制")
    print("  3. RLHF的两种KL使用方法")
    print("  4. 完整的实验对比流程")
    print("\n" + "="*60 + "\n")

    # 运行各个演示
    try:
        demo_kl_divergence()
        input("\n按Enter继续下一个演示...")

        demo_ppo()
        input("\n按Enter继续下一个演示...")

        demo_rlhf_methods()
        input("\n按Enter继续下一个演示...")

        demo_full_experiment()

    except KeyboardInterrupt:
        print("\n\n用户中断")

    print("\n" + "="*60)
    print("所有演示完成!")
    print("="*60)
    print("\n查看生成的文件:")
    print("  - ./CC_intro/experiments/comparison.png")
    print("  - ./CC_intro/experiments/results.json")
    print("\n详细文档请参考: ./CC_intro/README.md")


if __name__ == "__main__":
    main()
