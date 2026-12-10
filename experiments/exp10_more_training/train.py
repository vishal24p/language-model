
"""Experiment 10: Continue the four-head MLP model from 75k to 150k."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from language_model.data import get_batch
from language_model.models import FourHeadResidualMLPLanguageModel
from language_model.training import set_seed, validation_loss


CHECKPOINT = Path(
    "experiments/exp09_multihead/models/exp09_residual_mlp_4head_75k.pt"
)

EXPERIMENT_DIR = Path("experiments/exp10_more_training")
MODEL_DIR = EXPERIMENT_DIR / "models"
OUTPUT_DIR = EXPERIMENT_DIR / "outputs"

END_STEP = 150_000
SAVE_STEPS = {100_000, 125_000, 150_000}

LEARNING_RATE = 3e-4
BATCH_SIZE = 32
VAL_INTERVAL = 1_000
VAL_BATCHES = 20

# New random sequence: Experiment 09 did not save its RNG state.
SEED = 123

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_val_loss(model, config):
    return validation_loss(
        model,
        get_batch,
        BATCH_SIZE,
        config["context_length"],
        config["vocab_size"],
        VAL_BATCHES,
        DEVICE,
    )


def save_checkpoint(model, optimizer, config, step):
    path = MODEL_DIR / f"exp10_4head_mlp_{step // 1000}k.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "architecture": "residual_mlp_4head",
            "num_heads": 4,
            "train_steps": step,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "continued_from": str(CHECKPOINT),
        },
        path,
    )

    print(f"Saved: {path}", flush=True)


def main():
    # Restore Experiment 09 checkpoint.
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )

    if checkpoint.get("architecture") != "residual_mlp_4head":
        raise ValueError("Expected a four-head MLP checkpoint.")

    if checkpoint.get("train_steps") != 75_000:
        raise ValueError("Expected the 75k starting checkpoint.")

    if "optimizer_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain optimizer state.")

    # Prevent accidentally repeating completed training.
    if any(
        (MODEL_DIR / f"exp10_4head_mlp_{s // 1000}k.pt").exists()
        for s in SAVE_STEPS
    ):
        raise FileExistsError(
            "Experiment 10 checkpoints already exist. Do not restart."
        )

    config = checkpoint["config"]

    # Restore model weights.
    model = FourHeadResidualMLPLanguageModel(**config).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Restore AdamW optimizer and its training history.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE

    set_seed(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start_step = checkpoint["train_steps"]

    print(f"Device: {DEVICE}")
    print(f"Training steps: {start_step} -> {END_STEP}")
    print(f"Learning rate: {LEARNING_RATE}", flush=True)

    steps = [start_step]
    train_losses = [float("nan")]

    initial_val = get_val_loss(model, config)
    val_losses = [initial_val]

    print(
        f"step {start_step} | val {initial_val:.4f}",
        flush=True,
    )

    # Record loss measurements.
    with (OUTPUT_DIR / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "val_loss"])
        writer.writerow([start_step, "", initial_val])
        file.flush()

        running_loss = torch.zeros((), device=DEVICE)

        for step in range(start_step + 1, END_STEP + 1):
            model.train()

            x, y = get_batch(
                "train",
                BATCH_SIZE,
                config["context_length"],
                DEVICE,
            )

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, config["vocab_size"]),
                y.reshape(-1),
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.detach()

            # Evaluate every 1,000 steps.
            if step % VAL_INTERVAL == 0:
                train_loss = (
                    running_loss / VAL_INTERVAL
                ).item()

                running_loss.zero_()

                val_loss = get_val_loss(model, config)

                steps.append(step)
                train_losses.append(train_loss)
                val_losses.append(val_loss)

                writer.writerow([step, train_loss, val_loss])
                file.flush()

                print(
                    f"step {step} | "
                    f"train {train_loss:.4f} | "
                    f"val {val_loss:.4f}",
                    flush=True,
                )

            # Save at 100k, 125k, and 150k.
            if step in SAVE_STEPS:
                save_checkpoint(model, optimizer, config, step)

    # Generate training graph.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(steps, train_losses, label="Training loss")
    ax.plot(steps, val_losses, label="Validation loss")

    ax.set(
        title="Experiment 10 — Four-head MLP (75k to 150k)",
        xlabel="Training step",
        ylabel="Cross-entropy loss",
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.savefig(
        OUTPUT_DIR / "training_loss.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Training complete.")


if __name__ == "__main__":
    main()
