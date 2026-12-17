# Experiment 11: Increase Model Width to 128D

**What:** Train a 128-dimensional residual+MLP model with four attention heads.

**Why:** Test a wider token representation while retaining the residual, multi-head attention, and MLP components.

**Result:** Validation loss decreased from 5.5260 at 20k to 5.1863 at 50k. The 50k checkpoint reached a perplexity of 178.81 and top-1 accuracy of 18.66%.

**Files:** [Plots and metrics](outputs/), [evaluations](evaluations/), [checkpoints](models/).

**Run:** The training runner is not present in the current GitHub checkout yet.

[Project portfolio](https://vishal24p.vercel.app/projects/30k-language-model/)
