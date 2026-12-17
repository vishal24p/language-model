# Experiment 12: Extend the 128D Model to 300k

**What:** Continue training the 128-dimensional residual+MLP model with four attention heads to 300k steps.

**Why:** Measure how the wider architecture performs with substantially more training.

**Result:** At 300k steps, the model reached a validation loss of 4.7803, perplexity of 119.14, and top-1 accuracy of 22.31%.

**Files:** [Plots and metrics](outputs/), [evaluations](evaluations/), [checkpoints](models/).

**Run:** The training runner is not present in the current GitHub checkout yet.

[Project portfolio](https://vishal24p.vercel.app/projects/30k-language-model/)
