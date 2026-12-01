## Lab 04 – LoRA based Parameter-Efficient Fine Tuning using SFTTrainer

Course & Module PUSL 3205 – Large Language Models and Generative AI Supervised Fine Tuning (SFT) with Low-Rank Adaptation (LoRA)

Environment & Data Virtual Environment: python 3.12 .venv including libraries - transformers, peft, trl, datasets and accelerate. Base model: HuggingFaceTB/SmolLM2-360M-Instruct Data: self-created 32 question-answer query support data set for a computer shop LoRA settings: r = 8; lora_alpha = 16
Process overview

The notebook (lab04_experiment.ipynb) structures question-answer data. It then adds LoRA adapters to the relevant projection layer(s). The model is then fine-tuned using an SFTTrainer. Finally, outputs are analysed and contrasted between the base model and the fine-tuned adapter.
Output files:
Fine-tuned LoRA adapter and tokenizer parameters: results/lora_adapter/
Analysis & Issues

As only a limited number of parameters are modified by LoRA (r = 8), it is practicable to adapt a model for a given domain on local equipment, avoiding the high memory requirements of complete fine-tuning.
Whilst the limited size (32 examples) of the data set enables rapid acquisition of both domain and computer shop specific answering behaviours by the adapter, wider generalisability will be improved by working with greater, and more varied, instructive data.
