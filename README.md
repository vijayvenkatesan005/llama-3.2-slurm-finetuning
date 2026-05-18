# LLaMA 3.2 LLM Fine-Tuning Pipeline

This repository contains a specialized software engineering script optimized for fine-tuning the **LLaMA 3.2 3B Instruct** model. The implementation is specifically architected to execute efficiently under hardware-constrained environments, such as local compute clusters or high-performance computing (HPC) Slurm nodes, by leveraging advanced parameter-efficient fine-tuning (PEFT) and memory-saving techniques.

## 📌 Technical Implementations
The core script manages the end-to-end execution loop—handling dataset ingestion, dynamic prompt formatting for instruction-following models, and training execution.

Key optimizations implemented in the codebase include:
* **QLoRA 4-bit Quantization:** Utilizes `BitsAndBytesConfig` to compress the base model parameters into 4-bit NormalFloat (`nf4`), drastically reducing the active GPU VRAM footprint.
* **LoRA (PEFT):** Configures low-rank adaptation targeting key attention projection layers (`q_proj`, `v_proj`, `k_proj`, `o_proj`) via the Hugging Face `peft` library, freezing the base model while training a fraction of downstream parameters.
* **Memory Management:** Integrates gradient checkpointing and mixed-precision settings (FP16) to eliminate Out-Of-Memory (OOM) faults during heavy cluster workloads.
* **Structured Token Engineering:** Programmatically structures the input payload with the explicit formatting tokens (`<|begin_of_text|>`, `<|start_header_id|>`, etc.) strictly required by the LLaMA 3.2 chat template architecture.

## 🛠️ Tech Stack
* **Language:** Python
* **Libraries & Frameworks:** Hugging Face ecosystem (`transformers`, `peft`, `trl`, `datasets`), PyTorch

## 🚀 Usage & Deployment
The core execution script is fully decoupled and ready to be integrated directly into automated ML pipelines, interactive GPU compute environments, or wrapped within a scheduler batch submission script (such as Slurm `sbatch`).
