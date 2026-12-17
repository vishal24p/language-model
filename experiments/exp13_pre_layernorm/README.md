# Experiment 13: Add Pre-LayerNorm

**What:** Add pre-LayerNorm to the 128-dimensional residual model with four attention heads and an MLP.

**Why:** Test the effect of applying normalization before the attention and feed-forward transformations.

**Result:** At 300k steps, the model reached a validation loss of 4.7559, perplexity of 116.27, and top-1 accuracy of 22.41%. This is a small measured improvement over Experiment 12, but the training histories are not a fully matched comparison, so the difference cannot be attributed to LayerNorm alone.

**Files:** [Plots and metrics](outputs/), [evaluations](evaluations/), [checkpoints](models/).

**Run:** The training runner is not present in the current GitHub checkout yet.

[Project portfolio](https://vishal24p.vercel.app/projects/30k-language-model/)
