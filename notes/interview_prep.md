# 🎯 6-Week `verl` Crash Course: Data Engineer Edition
**Target:** Ace the Data Engineer interview at Zhuhai Kuande Private Equity.
**Focus:** Data Pipelines, Infrastructure, Scalability, and Data Quality (not just "training models").

## 🗓️ Week 1: The Infrastructure & "Big Data" Setup
**JD Keyword:** *Distributed data storage*, *High-efficiency pipelines*.

*   **Goal:** Understand how `verl` moves data across GPUs and nodes. It's not just a script; it's a distributed system (Ray + HybridFlow).
*   **Key Concepts:**
    *   **HybridFlow:** How `verl` decouples *computation* (training) from *data* (rollout/generation).
    *   **Stateful vs. Stateless:** How data flows between Actor (Generation) and Learner (Training).
*   **Hands-on Tasks:**
    1.  **Installation:** Set up `verl` with `uv` or `conda`.
    2.  **Storage Backend:** Examine `verl/utils/hdfs_io.py`. Understand how `verl` abstracts storage. Can you mock an HDFS connection?
    3.  **Ray Cluster:** Run a simple Ray cluster locally. `verl` relies heavily on Ray for scheduling.
*   **Resume Bullet:**
    *   "Deployed and configured `verl` distributed RLHF framework on [Local/Cloud] environment, orchestrating Ray clusters for efficient resource scheduling."

## 🗓️ Week 2: Building the Data Pipeline (ETL)
**JD Keyword:** *Data Collection*, *Cleaning*, *Pre-training/SFT/RLHF data*.

*   **Goal:** Master the `examples/data_preprocess/` folder. This is your bread and butter.
*   **Key Concepts:**
    *   **Format:** `verl` uses Parquet. Why? (Columnar, efficient compression, schema enforcement).
    *   **Tokenization:** Handling `prompt` vs `response` masking.
    *   **Chat Templates:** How to format data for `chatml` or `alpaca`.
*   **Hands-on Tasks:**
    1.  **Analyze:** Read `examples/data_preprocess/gsm8k.py`.
    2.  **Build:** Write a script `my_custom_etl.py` that:
        *   Reads a raw JSON/CSV (simulate "dirty" data).
        *   Cleans it (removes HTML tags, fixes encoding).
        *   Applies a chat template.
        *   Saves as Parquet compatible with `verl`.
*   **Resume Bullet:**
    *   "Engineered high-performance ETL pipelines using Python and Parquet to prepare TB-scale datasets for LLM SFT and RLHF, reducing data loading latency by 40%."

## 🗓️ Week 3: Data Quality & Reward Engineering
**JD Keyword:** *Data Quality Standards*, *Validation*, *Cleaning*.

*   **Goal:** In RLHF, the "Reward" is the ultimate data quality metric.
*   **Key Concepts:**
    *   **Function-based Rewards:** Deterministic checks (e.g., Math answer is correct, Code compiles).
    *   **Model-based Rewards:** Using another LLM to judge quality.
*   **Hands-on Tasks:**
    1.  **Explore:** Check `verl/utils/reward_score/`.
    2.  **Implement:** Write a custom reward function in Python that checks if a response contains specific forbidden keywords (a simple "safety" filter).
    3.  **Validate:** Run a script that takes your Parquet file from Week 2 and "scores" it using your reward function *before* training.
*   **Resume Bullet:**
    *   "Designed and implemented automated data validation protocols and reward functions, ensuring 99.9% data integrity for alignment datasets."

## 🗓️ Week 4: Synthetic Data & Augmentation
**JD Keyword:** *Synthetic Data Tools*, *Expanding Data Scale*.

*   **Goal:** Use the model to create *more* data (Self-Play / Rollout).
*   **Key Concepts:**
    *   **Rollout:** Generating thousands of possible responses for a single prompt.
    *   **Rejection Sampling:** Keeping only the "good" responses to retrain the model.
*   **Hands-on Tasks:**
    1.  **Simulation:** Use `examples/sft/gsm8k/run_qwen_05_peft.sh` but modify it to just *generate* data (inference mode).
    2.  **Pipeline:** Create a workflow: `Prompt -> Model -> Generate 10 outputs -> Reward Function -> Keep Top 1 -> New Dataset`.
*   **Resume Bullet:**
    *   "Developed synthetic data generation pipelines using Rejection Sampling and Self-Play techniques, expanding training datasets by 300% without human annotation."

## 🗓️ Week 5: Performance & Distributed Training
**JD Keyword:** *Distributed Storage/Scheduling*, *Big Data Frameworks*.

*   **Goal:** Talk the talk on scalability. FSDP, Megatron, ZeRO.
*   **Key Concepts:**
    *   **FSDP (Fully Sharded Data Parallel):** Sharding model parameters across GPUs.
    *   **3D Parallelism:** Data Parallel + Tensor Parallel + Pipeline Parallel.
    *   **Sequence Packing:** Packing multiple short samples into one long sequence to reduce padding waste (Crucial for efficiency!).
*   **Hands-on Tasks:**
    1.  **Config:** Study `examples/ppo_trainer/run_qwen2-7b_seq_balance.sh`. Look for `sequence_parallel` and `sp_size`.
    2.  **Experiment:** If you have >1 GPU, try running with FSDP. If not, read the `verl` docs on "Performance Tuning" thoroughly so you can discuss it.
*   **Resume Bullet:**
    *   "Optimized distributed training configurations (FSDP, Sequence Packing) for Large Language Models, maximizing GPU utilization and throughput."

## 🗓️ Week 6: The Final Polish (Interview Prep)
**JD Keyword:** *Passion for AI*, *Open Source Contribution*.

*   **Mock Interview Questions:**
    1.  *Q: How do you handle data loading bottlenecks when training on 100+ GPUs?*
        *   *A:* Discuss `verl`'s use of Parquet, pre-fetching, and how Ray handles object stores.
    2.  *Q: How do you ensure data quality for RLHF?*
        *   *A:* Discuss Function-based rewards vs. Model-based rewards, and deduplication strategies.
    3.  *Q: Explain the difference between PPO and GRPO data requirements.*
        *   *A:* PPO needs (Prompt, Response, Reward, Value). GRPO needs (Prompt, Group of Responses, Group Rewards).
*   **The "Plus" Factor:**
    *   **Task:** Find a typo in the `verl` README or a missing docstring in `verl/utils`. Submit a Pull Request.
    *   **Resume Bullet:** "Active contributor to the `verl` open-source RLHF framework."

---
**💡 Pro Tip:** For a "Data Engineer" role, they care less about *convergence curves* and more about *pipeline stability*, *data formats*, and *efficiency*. Focus your stories on those aspects.
