"""
实验对比框架

用于系统性地比较两种KL散度使用方法的性能
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List
import json


class DummyRLHFDataset(Dataset):
    """
    模拟RLHF数据集

    在真实场景中，这应该包含:
    - 用户提问
    - 模型生成的多个回答
    - 人类偏好标注
    """

    def __init__(self, num_samples=100, prompt_len=10, response_len=20, vocab_size=1000):
        self.num_samples = num_samples
        self.prompt_len = prompt_len
        self.response_len = response_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 生成随机提示和回答
        prompt = torch.randint(0, self.vocab_size, (self.prompt_len,))
        response = torch.randint(0, self.vocab_size, (self.response_len,))

        return {
            'prompts': prompt,
            'responses': response
        }


class ExperimentComparer:
    """
    实验对比器

    用于:
    1. 训练两个使用不同方法的模型
    2. 记录训练过程中的各种指标
    3. 可视化对比结果
    4. 保存实验结果
    """

    def __init__(self, save_dir='./experiments'):
        self.results = {
            'method1_in_reward': {
                'rewards': [],
                'kl': [],
                'loss': [],
                'penalized_rewards': []
            },
            'method2_in_loss': {
                'rewards': [],
                'kl': [],
                'policy_loss': [],
                'kl_loss': [],
                'total_loss': []
            }
        }
        self.save_dir = save_dir

        # 创建保存目录
        import os
        os.makedirs(save_dir, exist_ok=True)

    def run_comparison(
        self,
        trainer1,
        trainer2,
        dataloader,
        num_epochs=10,
        verbose=True
    ):
        """
        运行对比实验

        参数:
            trainer1: 使用方法1的训练器 (KL in Reward)
            trainer2: 使用方法2的训练器 (KL in Loss)
            dataloader: 数据加载器
            num_epochs: 训练轮数
            verbose: 是否打印详细信息
        """
        for epoch in range(num_epochs):
            if verbose:
                print(f"\n{'='*60}")
                print(f"Epoch {epoch+1}/{num_epochs}")
                print('='*60)

            # 训练方法1
            if verbose:
                print("\n[方法1: KL in Reward]")

            epoch_metrics1 = []
            for batch in dataloader:
                prompts = batch['prompts']
                responses = batch['responses']
                metrics1 = trainer1.train_step(prompts, responses)
                epoch_metrics1.append(metrics1)

            # 平均指标
            avg_metrics1 = self._average_metrics(epoch_metrics1)

            # 记录
            self.results['method1_in_reward']['rewards'].append(
                avg_metrics1['base_reward']
            )
            self.results['method1_in_reward']['kl'].append(
                avg_metrics1['kl_div']
            )
            self.results['method1_in_reward']['loss'].append(
                avg_metrics1['loss']
            )
            self.results['method1_in_reward']['penalized_rewards'].append(
                avg_metrics1['penalized_reward']
            )

            if verbose:
                for key, value in avg_metrics1.items():
                    print(f"  {key}: {value:.4f}")

            # 训练方法2
            if verbose:
                print("\n[方法2: KL in Loss]")

            epoch_metrics2 = []
            for batch in dataloader:
                prompts = batch['prompts']
                responses = batch['responses']
                metrics2 = trainer2.train_step(prompts, responses)
                epoch_metrics2.append(metrics2)

            # 平均指标
            avg_metrics2 = self._average_metrics(epoch_metrics2)

            # 记录
            self.results['method2_in_loss']['rewards'].append(
                avg_metrics2['base_reward']
            )
            self.results['method2_in_loss']['kl'].append(
                avg_metrics2['kl_div']
            )
            self.results['method2_in_loss']['policy_loss'].append(
                avg_metrics2['policy_loss']
            )
            self.results['method2_in_loss']['kl_loss'].append(
                avg_metrics2['kl_loss']
            )
            self.results['method2_in_loss']['total_loss'].append(
                avg_metrics2['total_loss']
            )

            if verbose:
                for key, value in avg_metrics2.items():
                    print(f"  {key}: {value:.4f}")

    def _average_metrics(self, metrics_list: List[Dict]) -> Dict:
        """计算指标的平均值"""
        avg = {}
        for key in metrics_list[0].keys():
            avg[key] = sum(m[key] for m in metrics_list) / len(metrics_list)
        return avg

    def plot_results(self, save_path=None):
        """
        可视化对比结果

        创建一个包含多个子图的图表:
        1. Reward对比
        2. KL散度对比
        3. Loss对比
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        epochs = range(1, len(self.results['method1_in_reward']['rewards']) + 1)

        # 1. Reward对比
        ax = axes[0, 0]
        ax.plot(
            epochs,
            self.results['method1_in_reward']['rewards'],
            label='Method 1 (KL in Reward)',
            marker='o',
            linewidth=2
        )
        ax.plot(
            epochs,
            self.results['method2_in_loss']['rewards'],
            label='Method 2 (KL in Loss)',
            marker='s',
            linewidth=2
        )
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Average Reward', fontsize=12)
        ax.set_title('Reward Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # 2. KL散度对比
        ax = axes[0, 1]
        ax.plot(
            epochs,
            self.results['method1_in_reward']['kl'],
            label='Method 1',
            marker='o',
            linewidth=2
        )
        ax.plot(
            epochs,
            self.results['method2_in_loss']['kl'],
            label='Method 2',
            marker='s',
            linewidth=2
        )
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('KL Divergence', fontsize=12)
        ax.set_title('KL Divergence from Reference', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # 3. Loss对比
        ax = axes[1, 0]
        ax.plot(
            epochs,
            self.results['method1_in_reward']['loss'],
            label='Method 1 (Total Loss)',
            marker='o',
            linewidth=2
        )
        ax.plot(
            epochs,
            self.results['method2_in_loss']['total_loss'],
            label='Method 2 (Total Loss)',
            marker='s',
            linewidth=2
        )
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        # 4. 方法2的loss分解
        ax = axes[1, 1]
        ax.plot(
            epochs,
            self.results['method2_in_loss']['policy_loss'],
            label='Policy Loss',
            marker='o',
            linewidth=2
        )
        ax.plot(
            epochs,
            self.results['method2_in_loss']['kl_loss'],
            label='KL Loss',
            marker='s',
            linewidth=2
        )
        ax.plot(
            epochs,
            self.results['method2_in_loss']['total_loss'],
            label='Total Loss',
            marker='^',
            linewidth=2,
            linestyle='--'
        )
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Method 2: Loss Breakdown', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图表
        if save_path is None:
            save_path = f'{self.save_dir}/comparison.png'

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n结果已保存到: {save_path}")

        return fig

    def save_results(self, filename='results.json'):
        """保存结果到JSON文件"""
        save_path = f'{self.save_dir}/{filename}'
        with open(save_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"结果数据已保存到: {save_path}")

    def print_summary(self):
        """打印实验总结"""
        print("\n" + "="*60)
        print("实验总结")
        print("="*60)

        # 方法1
        print("\n方法1 (KL in Reward):")
        print(f"  最终平均奖励: {self.results['method1_in_reward']['rewards'][-1]:.4f}")
        print(f"  最终KL散度: {self.results['method1_in_reward']['kl'][-1]:.4f}")
        print(f"  最终loss: {self.results['method1_in_reward']['loss'][-1]:.4f}")

        # 方法2
        print("\n方法2 (KL in Loss):")
        print(f"  最终平均奖励: {self.results['method2_in_loss']['rewards'][-1]:.4f}")
        print(f"  最终KL散度: {self.results['method2_in_loss']['kl'][-1]:.4f}")
        print(f"  最终总loss: {self.results['method2_in_loss']['total_loss'][-1]:.4f}")
        print(f"    - Policy loss: {self.results['method2_in_loss']['policy_loss'][-1]:.4f}")
        print(f"    - KL loss: {self.results['method2_in_loss']['kl_loss'][-1]:.4f}")

        # 对比
        print("\n对比:")
        reward_diff = abs(
            self.results['method1_in_reward']['rewards'][-1] -
            self.results['method2_in_loss']['rewards'][-1]
        )
        kl_diff = abs(
            self.results['method1_in_reward']['kl'][-1] -
            self.results['method2_in_loss']['kl'][-1]
        )

        print(f"  奖励差异: {reward_diff:.4f}")
        print(f"  KL散度差异: {kl_diff:.4f}")
        print("\n注意: 两种方法在数学上等价，差异主要来自:")
        print("  - 数值计算精度")
        print("  - 优化器的随机性")
        print("  - 梯度计算的顺序")
        print("="*60)


# ========================================
# 使用示例
# ========================================

if __name__ == "__main__":
    print("实验对比框架示例")
    print("\n注意: 这个示例使用模拟数据")
    print("在真实场景中，需要替换为真实的模型和数据\n")

    # 这里只是演示框架的使用
    # 实际运行需要导入真实的trainer

    from rlhf_trainer import RLHFTrainer

    # 创建模拟模型
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)

    # 创建两个独立的训练器
    policy1, ref1, reward1 = DummyModel(), DummyModel(), DummyModel()
    policy2, ref2, reward2 = DummyModel(), DummyModel(), DummyModel()

    trainer1 = RLHFTrainer(policy1, ref1, reward1, kl_method='in_reward')
    trainer2 = RLHFTrainer(policy2, ref2, reward2, kl_method='in_loss')

    # 创建数据集
    dataset = DummyRLHFDataset(num_samples=50)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # 运行对比实验
    comparer = ExperimentComparer(save_dir='./CC_intro/experiments')
    comparer.run_comparison(trainer1, trainer2, dataloader, num_epochs=5)

    # 可视化和保存结果
    comparer.plot_results()
    comparer.save_results()
    comparer.print_summary()
