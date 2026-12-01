# Lab 03: Character-Level Tiny Transformer from Scratch

## Course & Module
- **Course:** PUSL 3205 — Large Language Models and Generative AI
- **Topic:** Autoregressive Character-Level Transformer Architecture & Training

## Environment & Dataset
- **Virtual Environment:** `.venv` (Python 3.12) with PyTorch
- **Dataset:** `roneneldan/TinyStories` (character-level tokenization)
- **Model:** Custom `TinyTransformer` (`424,267` trainable parameters)

## Implementation Summary
- **Notebook (`tiny_transformer.ipynb`):** Implements token & positional embeddings, causal multi-head self-attention blocks, feed-forward layers, training loop, and autoregressive text generation.
- **Saved Artifacts:**
  - Model checkpoint: `results/tiny_transformer.pt`
  - Training loss visualization: `results/loss_curve.png`

## Key Observations & Limitations
- Character-level tokenization keeps the vocabulary compact and demonstrates next-token prediction from scratch, though it requires longer sequence contexts than subword tokenizers (BPE/WordPiece) to capture semantics.
- Training loss steadily decreases across steps, producing coherent short-story continuations within the `424K`-parameter budget.