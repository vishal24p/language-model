# Experiment 10: Extend the 64D Model to 150k

**What:** Continue training the 64-dimensional residual+MLP model with four attention heads from 75k to 150k steps.

**Why:** Measure whether additional training improves the existing architecture without changing its components or model width.

**Result:** Validation loss decreased from 5.3906 at 75k to 5.2192 at 150k. The 150k checkpoint reached a perplexity of 184.78 and top-1 accuracy of 18.35%.

**Files:** [Plots and metrics](outputs/), [evaluations](evaluations/), [checkpoints](models/).

**Needs:** `../exp09_multihead/models/exp09_residual_mlp_4head_75k.pt`.

**Run:** The training runner is not present in the current GitHub checkout yet.

[Project portfolio](https://vishal24p.vercel.app/projects/30k-language-model/)
