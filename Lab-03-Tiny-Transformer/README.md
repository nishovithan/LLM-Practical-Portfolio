## Lab 03 – From Scratch, Character-Level Tiny Transformer

Course & Module PUSL 3205 – Large Language Models and Generative AI Autoregressive Character level Transformer and Training

Environment & Data
Python 3.12 Virtual Environment (.venv) with PyTorch installed.
roneneldan/TinyStories dataset with character level tokenisation.
Unique ‘TinyTransformer’ model with 424,267 parameters.

Notes on Implementation The notebook (tiny_transformer.ipynb) includes components for; the embedding layers (token and position), causal multi-head self-attention, dense (feed forward) layers, model training and autoregressive text generation. Model and training loss data was saved as; Model file: results/tinny_transformer.pt Training loss plot: results/loss_curve.png
Interesting Points and Constraints

Character-level tokenisation produces a relatively small vocabulary. Furthermore, it enables true-from-scratch prediction of subsequent tokens. However, compared to subword tokenisers (such as BPE and WordPiece), increased context window size is needed to sufficiently represent meaning.
Training loss progressively reduced. Despite only having 424K parameters, the model successfully generated sensible extensions to input short stories.
