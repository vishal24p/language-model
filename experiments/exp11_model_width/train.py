
"""Experiment 11: Train a wider four-head + MLP model from scratch."""

import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from language_model.data import get_batch
from language_model.models import FourHeadResidualMLPLanguageModel
from language_model.training import set_seed, validation_loss


CONFIG = {
    "vocab_size": 16_384,
    "context_length": 128,
    "embed_dim": 128,
    "head_size": 128,
}

END_STEP = 150_000
SAVE_STEPS = {20_000, 50_000, 75_000, 100_000, 125_000, 150_000}
BATCH_SIZE = 32
VAL_INTERVAL = 1_000
VAL_BATCHES = 20
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ROOT = Path("experiments/exp11_model_width")
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"


def checkpoint_path(step):
    return MODEL_DIR / f"exp11_4head_mlp_128d_{step // 1000}k.pt"


@torch.no_grad()
def get_val_loss(model):
    return validation_loss(
        model, get_batch, BATCH_SIZE, CONFIG["context_length"],
        CONFIG["vocab_size"], VAL_BATCHES, DEVICE,
    )


def save_checkpoint(model, optimizer, step):
    # Save RNG state for reproducible continuation after interruption.
    name, keys, position, has_gauss, cached = np.random.get_state()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": CONFIG,
            "architecture": "residual_mlp_4head",
            "num_heads": 4,
            "train_steps": step,
            "learning_rate": LEARNING_RATE,
            "rng_numpy": (
                name, torch.from_numpy(keys.copy()),
                position, has_gauss, cached,
            ),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else []
            ),
        },
        checkpoint_path(step),
    )

    print(f"Saved: {checkpoint_path(step)}", flush=True)


def restore_rng(checkpoint):
    name, keys, position, has_gauss, cached = checkpoint["rng_numpy"]

    np.random.set_state(
        (name, keys.numpy(), position, has_gauss, cached)
    )
    torch.set_rng_state(checkpoint["rng_torch"])

    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["rng_cuda"])


def begin_second_phase(model):
    # Match Experiment 10: seed 123 and initial validation at 75k.
    set_seed(123)
    get_val_loss(model)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    saved_steps = sorted(
        step for step in SAVE_STEPS if checkpoint_path(step).exists()
    )
    start_step = saved_steps[-1] if saved_steps else 0

    if start_step == END_STEP:
        print("Experiment 11 is already trained to 150k. Run eval.py.")
        return

    if start_step:
        # Resume from the latest saved Experiment 11 checkpoint.
        checkpoint = torch.load(
            checkpoint_path(start_step),
            map_location="cpu",
            weights_only=True,
        )

        if (
            checkpoint["config"] != CONFIG
            or checkpoint["architecture"] != "residual_mlp_4head"
            or checkpoint["train_steps"] != start_step
        ):
            raise ValueError("Checkpoint is not from Experiment 11.")

        model = FourHeadResidualMLPLanguageModel(**CONFIG).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE
        )
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        restore_rng(checkpoint)

        # Discard measurements beyond the restored checkpoint.
        with METRICS_PATH.open(newline="", encoding="utf-8") as file:
            rows = [
                row for row in csv.DictReader(file)
                if int(row["step"]) <= start_step
            ]

    else:
        if METRICS_PATH.exists():
            raise FileExistsError(
                "Metrics exist without a checkpoint; move them before starting."
            )

        # New model, initialized from scratch.
        set_seed(42)
        model = FourHeadResidualMLPLanguageModel(**CONFIG).to(DEVICE)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE
        )

        # Match the batch-sampling start of Experiment 09.
        set_seed(42)
        rows = []

    parameter_count = sum(p.numel() for p in model.parameters())
    assert parameter_count == 4_407_936, "Unexpected model architecture."

    print(f"Device: {DEVICE}", flush=True)
    print(f"Model: 4 heads, 128D, {parameter_count:,} parameters", flush=True)
    print(f"Training: {start_step:,} -> {END_STEP:,} steps", flush=True)

    if start_step == 75_000:
        begin_second_phase(model)

    elapsed_before = (
        float(rows[-1]["elapsed_seconds"]) if rows else 0.0
    )
    started = time.perf_counter()
    running_loss = torch.zeros((), device=DEVICE)

    fieldnames = [
        "step", "train_loss", "val_loss", "elapsed_seconds"
    ]

    with METRICS_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()

        for step in range(start_step + 1, END_STEP + 1):
            model.train()

            x, y = get_batch(
                "train",
                BATCH_SIZE,
                CONFIG["context_length"],
                DEVICE,
            )

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, CONFIG["vocab_size"]),
                y.reshape(-1),
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.detach()

            if step % VAL_INTERVAL == 0:
                train_loss = (
                    running_loss / VAL_INTERVAL
                ).item()
                running_loss.zero_()

                val_loss = get_val_loss(model)
                elapsed = (
                    elapsed_before + time.perf_counter() - started
                )

                row = {
                    "step": step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "elapsed_seconds": elapsed,
                }

                writer.writerow(row)
                rows.append(row)
                file.flush()

                print(
                    f"step {step} | "
                    f"train {train_loss:.4f} | "
                    f"val {val_loss:.4f} | "
                    f"{elapsed / 60:.1f} min",
                    flush=True,
                )

            if step in SAVE_STEPS:
                save_checkpoint(model, optimizer, step)

            if step == 75_000:
                begin_second_phase(model)

    # Training graph
    fig, ax = plt.subplots(figsize=(10, 6))
    steps = [int(row["step"]) for row in rows]

    ax.plot(
        steps,
        [float(row["train_loss"]) for row in rows],
        label="Training loss",
    )
    ax.plot(
        steps,
        [float(row["val_loss"]) for row in rows],
        label="Validation loss",
    )

    ax.set(
        title="Experiment 11 — Model Width (128D)",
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

    print(f"Training complete. Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
