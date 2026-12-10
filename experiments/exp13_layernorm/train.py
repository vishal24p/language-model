"""Experiment 13: 128D + 4 heads + GELU MLP + pre-LayerNorm, scratch to 300k.

From project root:
    uv run python -m experiments.exp13_layernorm.train

Re-running resumes from the latest saved Experiment 13 checkpoint.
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

from language_model.models import FourHeadPreLNLanguageModel
from language_model.data import get_batch
from language_model.training import set_seed, validation_loss


CONFIG = {
    "vocab_size": 16_384,
    "context_length": 128,
    "embed_dim": 128,
    "head_size": 128,
}
ARCHITECTURE = "residual_mlp_4head_prenorm"
END_STEP = 300_000
SAVE_STEPS = (20_000, 50_000, 75_000, 100_000, 125_000,
              150_000, 200_000, 250_000, 300_000)
LEARNING_RATE = 3e-4
BATCH_SIZE = 32
VAL_INTERVAL = 1_000
VAL_BATCHES = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ROOT = Path("experiments/exp13_layernorm")
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.csv"
FIELDS = ("step", "train_loss", "val_loss", "elapsed_seconds")


def checkpoint_path(step):
    return MODEL_DIR / f"exp13_prenorm_128d_{step // 1000}k.pt"


def sampled_val_loss(model):
    return validation_loss(
        model, get_batch, BATCH_SIZE, CONFIG["context_length"],
        CONFIG["vocab_size"], VAL_BATCHES, DEVICE,
    )


def capture_rng():
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "rng_numpy": (name, torch.from_numpy(keys.copy()), position,
                      has_gauss, cached),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else []),
    }


def restore_rng(checkpoint):
    name, keys, position, has_gauss, cached = checkpoint["rng_numpy"]
    np.random.set_state((name, keys.numpy(), position, has_gauss, cached))
    torch.set_rng_state(checkpoint["rng_torch"])
    if torch.cuda.is_available():
        saved = checkpoint["rng_cuda"]
        if len(saved) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from checkpoint")
        torch.cuda.set_rng_state_all(saved)


def save_checkpoint(model, optimizer, step):
    path = checkpoint_path(step)
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": CONFIG,
        "architecture": ARCHITECTURE,
        "num_heads": 4,
        "train_steps": step,
        "learning_rate": LEARNING_RATE,
        **capture_rng(),
    }, temporary)
    temporary.replace(path)
    print(f"Saved: {path}", flush=True)


def plot_metrics(rows):
    fig, ax = plt.subplots(figsize=(10, 6))
    x = [int(row["step"]) for row in rows]
    ax.plot(x, [float(row["train_loss"]) for row in rows],
            label="Training loss")
    ax.plot(x, [float(row["val_loss"]) for row in rows],
            label="Validation loss (sampled)")
    ax.set(title="Experiment 13 — 128D Pre-LayerNorm",
           xlabel="Training step", ylabel="Cross-entropy loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(OUTPUT_DIR / "training_loss.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)


def phase_two_sampling(model):
    """Match Exp11: after 75k, seed 123 and consume one 20-batch validation.

    This reproduces the control's sampling schedule when running continuously
    or when resuming from the 75k checkpoint.
    """
    set_seed(123)
    sampled_val_loss(model)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing = [s for s in SAVE_STEPS if checkpoint_path(s).is_file()]
    start_step = max(existing, default=0)
    if start_step == END_STEP:
        print("Experiment 13 already has a 300k checkpoint.")
        return

    if start_step:
        source = checkpoint_path(start_step)
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        if (checkpoint.get("architecture") != ARCHITECTURE
                or checkpoint.get("config") != CONFIG
                or checkpoint.get("train_steps") != start_step
                or checkpoint.get("learning_rate") != LEARNING_RATE
                or checkpoint.get("num_heads") != 4):
            raise ValueError(f"Wrong checkpoint: {source}")
        for key in ("model_state_dict", "optimizer_state_dict",
                    "rng_numpy", "rng_torch", "rng_cuda"):
            if key not in checkpoint:
                raise ValueError(f"Checkpoint missing: {key}")

        model = FourHeadPreLNLanguageModel(**CONFIG).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        restore_rng(checkpoint)  # AFTER model initialization

        if not METRICS_PATH.is_file():
            raise FileNotFoundError(f"Missing prior metrics: {METRICS_PATH}")
        with METRICS_PATH.open(newline="", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file)
                    if int(row["step"]) <= start_step]
        if not rows or int(rows[-1]["step"]) != start_step:
            raise ValueError("Metrics do not contain the resume checkpoint")
    else:
        if METRICS_PATH.exists():
            raise FileExistsError(
                "Metrics exist without a checkpoint; archive them before restarting."
            )
        set_seed(42)
        model = FourHeadPreLNLanguageModel(**CONFIG).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        set_seed(42)  # Match Experiment 11 training sample sequence
        rows = []

    params = sum(p.numel() for p in model.parameters())
    if CONFIG["embed_dim"] == 128 and params != 4_408_704:
        raise ValueError(f"Unexpected parameter count: {params}")

    if start_step == 75_000:
        phase_two_sampling(model)

    elapsed_prior = float(rows[-1]["elapsed_seconds"]) if rows else 0.0
    started = time.perf_counter()
    running_loss = torch.zeros((), device=DEVICE)

    print(f"Device: {DEVICE} | Params: {params:,}")
    print(f"Architecture: {ARCHITECTURE}")
    print(f"Training from {start_step:,} to {END_STEP:,} steps", flush=True)

    with METRICS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()

        for step in range(start_step + 1, END_STEP + 1):
            model.train()
            x, y = get_batch("train", BATCH_SIZE,
                             CONFIG["context_length"], DEVICE)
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
                val_loss = sampled_val_loss(model)
                elapsed = elapsed_prior + time.perf_counter() - started
                record = {"step": step, "train_loss": train_loss,
                          "val_loss": val_loss, "elapsed_seconds": elapsed}
                rows.append(record)
                writer.writerow(record)
                file.flush()
                print(f"step {step} | train {train_loss:.4f} | "
                      f"val {val_loss:.4f} | {elapsed / 60:.1f} min",
                      flush=True)

            if step in SAVE_STEPS:
                save_checkpoint(model, optimizer, step)
                plot_metrics(rows)

            if step == 75_000:
                phase_two_sampling(model)

    print(f"Experiment 13 completed. Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
