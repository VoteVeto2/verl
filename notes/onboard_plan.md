# 🚀 4-Week Onboarding Plan: Mastering `verl` Framework

Welcome to the team! 🌟 This 4-week plan is designed to take you from "Zero to Hero" with the `verl` (Volcano Engine Reinforcement Learning) framework. Your ultimate goal is to master RLHF (Reinforcement Learning from Human Feedback) and fine-tune a 0.5B toy model.

## 📅 Week 1: Environment Setup & Supervised Fine-Tuning (SFT)
**Goal:** Get your hands dirty! Set up the environment and run your first training job.

### Days 1-2: Environment Setup
1.  **Explore the Repo:**
    *   Read `README.md` thoroughly to understand the architecture (HybridFlow, Actor, Rollout, Critic, Ref).
    *   Browse `verl/` to see the source code structure.
2.  **Installation:**
    *   Follow the [Installation Guide](https://verl.readthedocs.io/en/latest/start/install.html).
    *   Create a virtual environment (using `uv` or `conda`).
    *   Install dependencies: `pip install -e .`
3.  **Verify Installation:**
    *   Run a simple python import: `python -c "import verl; print(verl.__version__)"`

### Days 3-5: Your First SFT Run (The 0.5B Toy Model)
We will start with Supervised Fine-Tuning (SFT) on a small model (Qwen-0.5B) to ensure your hardware and environment are working correctly.
*   **Target Script:** `examples/sft/gsm8k/run_qwen_05_peft.sh`
*   **Task:**
    1.  Prepare the GSM8K dataset (follow instructions in `examples/sft/gsm8k/README.md` or similar).
    2.  Run the `run_qwen_05_peft.sh` script.
    3.  **Homework:** Analyze the script. What is `fsdp_config`? What is `lora_rank`? How does `verl` handle data loading?

---

## 📅 Week 2: Data Pipeline & Reward Modeling
**Goal:** Garbage in, garbage out. Understand how to prepare data and define what "good" looks like.

### Days 1-2: Data Preprocessing
*   **Explore:** `examples/data_preprocess/`
*   **Task:**
    *   Understand the required data format (Parquet).
    *   Write a simple script to convert a small custom dataset (e.g., 10 samples of Q&A) into the `verl` format.
    *   Learn about `Prompt` and `Response` fields.

### Days 3-5: Reward Modeling (RM)
RLHF needs a Reward Model to judge the quality of responses.
*   **Concept:** Read about Reward Models in the [Documentation](https://verl.readthedocs.io/en/latest/preparation/reward_function.html).
*   **Code Study:** Look at `examples/ppo_trainer/run_qwen2-7b_rm.sh` (even if you don't run it, understand the config).
*   **Task:**
    *   Understand the difference between **Model-based Reward** (a separate neural net) and **Function-based Reward** (e.g., checking if a math answer is correct).
    *   For our 0.5B math model, we will likely use a **Function-based Reward** (checking the final answer).

---

## 📅 Week 3: Deep Dive into RLHF (PPO)
**Goal:** The core of the magic. Proximal Policy Optimization (PPO).

### Days 1-3: Understanding PPO in `verl`
*   **Concept:** Read [PPO in verl](https://verl.readthedocs.io/en/latest/algo/ppo.html).
*   **Architecture:** Understand the 4 models involved:
    1.  **Actor:** The model being trained (Policy).
    2.  **Critic:** Estimates the value of a state (Value function).
    3.  **Ref (Reference):** The original frozen model (to prevent the Actor from drifting too far, KL Divergence).
    4.  **Reward Model:** Gives the score.
*   **Code Study:** `verl/workers/actor.py`, `verl/workers/critic.py`.

### Days 4-5: Running PPO with Qwen-0.5B
*   **Challenge:** The default examples use 7B models. You need to adapt them for 0.5B.
*   **Task:**
    1.  Copy `examples/ppo_trainer/run_qwen2-7b_seq_balance.sh` to `run_qwen_05_ppo.sh`.
    2.  Modify the `model_path` to point to Qwen-0.5B (or your SFT checkpoint from Week 1).
    3.  Adjust batch sizes and memory settings to fit your GPU.
    4.  Run it! Monitor the `reward/mean` curve in WandB/Tensorboard.

---

## 📅 Week 4: Advanced Topics & Capstone Project
**Goal:** Modern techniques (GRPO) and your final project.

### Days 1-2: GRPO (Group Relative Policy Optimization)
*   **Why?** It's the algorithm behind DeepSeek-R1. It removes the need for a Critic model (saving huge memory!) by comparing a group of outputs against each other.
*   **Explore:** `examples/grpo_trainer/`
*   **Task:** Read the code in `examples/grpo_trainer/run_qwen2-7b.sh` and understand how it differs from PPO.

### Days 3-5: 🎓 Capstone Project: "Mini-R1"
**Objective:** Fine-tune Qwen-0.5B to solve simple math problems using GRPO.
1.  **Data:** Use GSM8K (math) dataset.
2.  **Algorithm:** GRPO.
3.  **Reward:** Function-based (check if the numerical answer matches the ground truth).
4.  **Execution:**
    *   Create a config `grpo_qwen05.yaml`.
    *   Train for a few epochs.
    *   **Evaluation:** Compare the "Before" (Base/SFT) vs. "After" (RLHF) accuracy on a held-out test set.
5.  **Deliverable:** A short report (or Jupyter Notebook) showing the training loss curve and example outputs where the model "learned" to reason better.

---

## 📚 Resources
*   **Docs:** [verl.readthedocs.io](https://verl.readthedocs.io/)
*   **Paper:** [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256v2)
*   **Community:** Join the Slack/WeChat groups mentioned in README if you get stuck!

Good luck, intern! We expect great things from you. 😉
