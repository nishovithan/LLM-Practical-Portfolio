# Lab 04: Parameter-Efficient Fine-Tuning (LoRA) with SFTTrainer

## Course & Module
- **Course:** PUSL 3205 — Large Language Models and Generative AI
- **Topic:** Supervised Fine-Tuning (SFT) using Low-Rank Adaptation (LoRA)

## Environment & Dataset
- **Virtual Environment:** `.venv` (Python 3.12) with `transformers`, `peft`, `trl`, `datasets`, and `accelerate`
- **Base Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`
- **Dataset:** Custom 32-pair Computer Shop Customer Support Q&A dataset
- **LoRA Configuration:** Rank `r = 8`, `lora_alpha = 16`

## Implementation Summary
- **Notebook (`lab04_experiment.ipynb`):** Formats instruction-response pairs, attaches LoRA adapters to target projection layers, trains with `SFTTrainer`, and compares base model vs. fine-tuned adapter responses.
- **Saved Artifacts:**
  - Trained LoRA adapter weights & tokenizer config: `results/lora_adapter/`

## Key Observations & Limitations
- LoRA updates only a small fraction of parameters (`r = 8`), making domain adaptation feasible on local hardware without full fine-tuning memory overhead.
- With a small 32-example dataset, the adapter learns domain style and shop-specific responses quickly, though broader generalization requires larger, more diverse instruction data.