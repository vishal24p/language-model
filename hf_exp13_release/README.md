---
library_name: pytorch
pipeline_tag: text-generation
license: mit
tags:
- causal-language-model
- multi-head-attention
- layernorm
- from-scratch
---

# Four-Head Pre-LayerNorm Language Model — 300k

A PyTorch next-token language model trained for 300,000 steps. It continues text and is not a chat model.

## Model

| Setting | Value |
| --- | ---: |
| Vocabulary | 16,384 |
| Context length | 128 tokens |
| Embedding / head size | 128 / 128 |
| Attention heads | 4 |
| Features per attention head | 32 |
| Parameters | 4,408,704 |
| Architecture | Pre-LayerNorm, residual attention and MLP |

The model uses learned token and position embeddings, causal self-attention, and a two-layer GELU MLP. It applies LayerNorm before attention and the MLP, and a final LayerNorm before the output layer. Residual connections surround both attention and the MLP. See [attention.py](attention.py).

## Training and evaluation

The model was trained from scratch with next-token cross-entropy. Training used AdamW, a learning rate of `3e-4`, and a batch size of 32 sequences. Each sequence had 128 tokens. The training code reads token IDs from a local `data/train.bin` file. The source dataset and its composition are not documented in the available project files.

This graph shows training loss and sampled validation loss during Experiment 13. Sampled validation used 20 batches at each 1,000-step interval. These values are separate from the fixed-window evaluation below.

![Experiment 13 training and validation loss](graphs/training_loss.png)

Fixed-window validation used 1,024 evenly spaced windows from the local validation file. Each window contained 128 prediction targets, for 131,072 evaluated tokens. Loss is mean next-token cross-entropy; perplexity is its exponential. Top-1 accuracy is the fraction of targets for which the most likely token was correct.

| Metric | Result |
| --- | ---: |
| Validation loss | 4.7559 |
| Perplexity | 116.27 |
| Top-1 accuracy | 22.41% |

Experiment 12 reached a validation loss of 4.7803 at 300k steps. Training histories were not fully matched, so the difference cannot be attributed to LayerNorm alone.

## Run

```bash
pip install torch regex
python generate.py
```

Enter a prompt to continue it. Type `exit` to quit. The script uses CUDA when available. Otherwise, it uses the CPU. The model has a short context window and is not instruction-tuned. Its output may be incoherent.

Generation keeps the most recent 128 prompt and generated tokens. It samples up to 100 new tokens with temperature `0.8` and top-k `50`, and stops early on the end-of-text token. These settings are in [generate.py](generate.py).

## Limitations

This is a small experimental model for text continuation. Its evaluation covers one local validation split and does not establish performance on other datasets. Generated text may be inaccurate, biased, or unsafe. The release does not include the training or validation data.

## Files

- `model/exp13_prenorm_128d_300k.pt` — checkpoint.
- `generate.py` — interactive generation.
- `attention.py`, `tokenizer.py`, `pretokenizer.py` — model and tokenizer code.
- `tokenizer_model.json` — tokenizer vocabulary and merge data.
- `graphs/training_loss.png` — Experiment 13 training graph.
- [LICENSE](LICENSE) — MIT license.
