
"""Evaluate all model checkpoints using fixed validation windows."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from language_model.data import val_data
from language_model.models import (
    SingleHeadLanguageModel,
    ResidualSingleHeadLanguageModel,
    ResidualMLPLanguageModel,
    FourHeadResidualMLPLanguageModel,
    FourHeadPreLNLanguageModel,
)


VAL_PATH = Path("data/val.bin")
EVAL_WINDOWS = 1024
BATCH_SIZE = 32

MODEL_CLASSES = {
    "baseline": SingleHeadLanguageModel,
    "residual": ResidualSingleHeadLanguageModel,
    "residual_mlp": ResidualMLPLanguageModel,
    "residual_mlp_4head": FourHeadResidualMLPLanguageModel,
    "residual_mlp_4head_prenorm": FourHeadPreLNLanguageModel,
}


def evaluate(checkpoint_path: Path):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["config"]
    context = config["context_length"]
    architecture = checkpoint.get("architecture", "baseline")

    if architecture not in MODEL_CLASSES:
        raise ValueError(
            f"Unknown architecture: {architecture}"
        )

    model = MODEL_CLASSES[architecture](**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    last_start = len(val_data) - context - 1

    if last_start < 0:
        raise ValueError("Validation data is too short.")

    starts = np.linspace(
        0,
        last_start,
        EVAL_WINDOWS,
        dtype=np.int64,
    )

    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for offset in range(0, EVAL_WINDOWS, BATCH_SIZE):
            sample = starts[offset:offset + BATCH_SIZE]

            x = np.stack([
                val_data[int(s):int(s) + context]
                for s in sample
            ])

            y = np.stack([
                val_data[int(s) + 1:int(s) + context + 1]
                for s in sample
            ])

            x = torch.from_numpy(
                x.astype(np.int64)
            ).to(device)

            y = torch.from_numpy(
                y.astype(np.int64)
            ).to(device)

            logits = model(x)

            loss_sum += F.cross_entropy(
                logits.reshape(-1, config["vocab_size"]),
                y.reshape(-1),
                reduction="sum",
            ).item()

            correct += (
                logits.argmax(dim=-1) == y
            ).sum().item()

            total += y.numel()

    val_loss = loss_sum / total

    result = {
        "checkpoint": checkpoint_path.as_posix(),
        "architecture": architecture,
        "train_steps": checkpoint.get("train_steps"),
        "validation_file": str(VAL_PATH),
        "validation_sha256": hashlib.sha256(
            VAL_PATH.read_bytes()
        ).hexdigest(),
        "windows": EVAL_WINDOWS,
        "evaluated_tokens": total,
        "context_length": context,
        "validation_loss": val_loss,
        "perplexity": math.exp(val_loss),
        "top1_accuracy_percent": 100 * correct / total,
    }

    output_path = (
        checkpoint_path.parent.parent
        / "evaluations"
        / f"{checkpoint_path.stem}.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))
    print(f"Saved results to: {output_path}")

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=Path(
            "experiments/exp03_learning_rate/models/"
            "exp03_lr_3e-4_50k.pt"
        ),
        help="Path to model checkpoint",
    )

    args = parser.parse_args()
    evaluate(args.checkpoint)


if __name__ == "__main__":
    main()
