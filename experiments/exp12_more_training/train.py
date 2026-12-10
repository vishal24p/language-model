"""Experiment 12: continue Experiment 11's 128D four-head model from 150k to 300k.

Run from project root:
    uv run python -m experiments.exp12_more_training.train
"""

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
from language_model.training import validation_loss


CONFIG = {
    "vocab_size": 16_384,
    "context_length": 128,
    "embed_dim": 128,
    "head_size": 128,
}

SOURCE = Path(
    "experiments/exp11_model_width/models/exp11_4head_mlp_128d_150k.pt"
)
EXP11_METRICS = Path("experiments/exp11_model_width/outputs/metrics.csv")
ROOT = Path("experiments/exp12_more_training")
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"

START_STEP = 150_000
END_STEP = 300_000
SAVE_STEPS = (200_000, 250_000, 300_000)
LEARNING_RATE = 3e-4
BATCH_SIZE = 32
VAL_INTERVAL = 1_000
VAL_BATCHES = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FIELDS = ("step", "train_loss", "val_loss", "elapsed_seconds")


def checkpoint_path(step):
    return MODEL_DIR / f"exp12_4head_mlp_128d_{step // 1000}k.pt"


def check_checkpoint(checkpoint, step):
    if (
        checkpoint.get("architecture") != "residual_mlp_4head"
        or checkpoint.get("num_heads") != 4
        or checkpoint.get("config") != CONFIG
        or checkpoint.get("train_steps") != step
        or checkpoint.get("learning_rate") != LEARNING_RATE
    ):
        raise ValueError(f"Checkpoint settings do not match Experiment 12: step {step}")

    required = (
        "model_state_dict", "optimizer_state_dict",
        "rng_numpy", "rng_torch", "rng_cuda",
    )
    if any(key not in checkpoint for key in required):
        raise ValueError(
            "Checkpoint is missing optimizer or RNG state; cannot safely resume."
        )


def restore_rng(checkpoint):
    name, keys, position, has_gauss, cached = checkpoint["rng_numpy"]
    np.random.set_state(
        (name, keys.cpu().numpy(), position, has_gauss, cached)
    )
    torch.set_rng_state(checkpoint["rng_torch"].cpu())
    if torch.cuda.is_available():
        states = checkpoint["rng_cuda"]
        if len(states) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from the saved RNG state.")
        torch.cuda.set_rng_state_all(states)


def capture_rng():
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "rng_numpy": (
            name, torch.from_numpy(keys.copy()), position, has_gauss, cached,
        ),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def save_checkpoint(model, optimizer, step):
    destination = checkpoint_path(step)
    temporary = destination.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": CONFIG,
            "architecture": "residual_mlp_4head",
            "num_heads": 4,
            "train_steps": step,
            "learning_rate": LEARNING_RATE,
            "continued_from": str(SOURCE),
            **capture_rng(),
        },
        temporary,
    )
    temporary.replace(destination)
    print(f"Saved: {destination}", flush=True)


def read_exp11_baseline():
    if not EXP11_METRICS.is_file():
        return {"step": START_STEP, "train_loss": "", "val_loss": "", "elapsed_seconds": 0}
    with EXP11_METRICS.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row["step"]) == START_STEP:
                return {
                    "step": START_STEP,
                    "train_loss": row["train_loss"],
                    "val_loss": row["val_loss"],
                    "elapsed_seconds": 0,
                }
    return {"step": START_STEP, "train_loss": "", "val_loss": "", "elapsed_seconds": 0}


def plot_metrics(rows):
    fig, ax = plt.subplots(figsize=(10, 6))
    for column, label in (
        ("train_loss", "Training loss"),
        ("val_loss", "Validation loss (sampled batches)"),
    ):
        points = [(int(row["step"]), float(row[column])) for row in rows if row[column] != ""]
        if points:
            ax.plot([x for x, _ in points], [y for _, y in points], label=label)

    ax.axvline(START_STEP, linestyle="--", alpha=0.5, label="Experiment 11 (150k)")
    ax.set(
        title="Experiment 12 — 128D model continued to 300k",
        xlabel="Training step",
        ylabel="Cross-entropy loss",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(OUTPUT_DIR / "training_loss.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Finish Experiment 11 first; missing checkpoint: {SOURCE}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    completed = [step for step in SAVE_STEPS if checkpoint_path(step).is_file()]
    start_step = max(completed, default=START_STEP)
    source = checkpoint_path(start_step) if completed else SOURCE
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    check_checkpoint(checkpoint, start_step)

    if start_step == END_STEP:
        print("Experiment 12 is already complete (300k checkpoint exists).")
        return

    model = FourHeadResidualMLPLanguageModel(**CONFIG).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != 4_407_936:
        raise ValueError(f"Unexpected parameter count: {parameter_count}")

    # Restore *after* creating the model; model construction uses torch RNG.
    # Do not run an initial validation pass: that would change the data RNG.
    restore_rng(checkpoint)

    if completed:
        if not METRICS_PATH.is_file():
            raise FileNotFoundError(
                "Experiment 12 checkpoint exists but metrics.csv is missing."
            )
        with METRICS_PATH.open(newline="", encoding="utf-8") as file:
            rows = [
                row for row in csv.DictReader(file)
                if int(row["step"]) <= start_step
            ]
        if not any(int(row["step"]) == start_step for row in rows):
            raise ValueError("Metrics do not include the restored checkpoint step.")
    else:
        if METRICS_PATH.exists():
            print("No Experiment 12 checkpoint yet; restarting from 150k and replacing its partial log.")
        rows = [read_exp11_baseline()]

    elapsed_before = float(rows[-1]["elapsed_seconds"])
    started = time.perf_counter()
    running_loss = torch.zeros((), device=DEVICE)

    print(f"Device: {DEVICE}")
    print(f"Model: 4 heads, 128D, {parameter_count:,} parameters")
    print(f"Restored: {source}")
    print(f"Training: {start_step:,} -> {END_STEP:,} steps", flush=True)

    with METRICS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()

        for step in range(start_step + 1, END_STEP + 1):
            model.train()
            x, y = get_batch("train", BATCH_SIZE, CONFIG["context_length"], DEVICE)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, CONFIG["vocab_size"]), y.reshape(-1)
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach()

            if step % VAL_INTERVAL == 0:
                train_loss = (running_loss / VAL_INTERVAL).item()
                running_loss.zero_()
                val_loss = validation_loss(
                    model, get_batch, BATCH_SIZE, CONFIG["context_length"],
                    CONFIG["vocab_size"], VAL_BATCHES, DEVICE,
                )
                elapsed = elapsed_before + time.perf_counter() - started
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
                    f"step {step} | train {train_loss:.4f} | "
                    f"val {val_loss:.4f} | {elapsed / 60:.1f} min",
                    flush=True,
                )

            if step in SAVE_STEPS:
                save_checkpoint(model, optimizer, step)
                plot_metrics(rows)

    print(f"Experiment 12 complete. Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
