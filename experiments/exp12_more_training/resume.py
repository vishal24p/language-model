
"""Resume Experiment 12 from the latest saved checkpoint."""

import shutil

from experiments.exp12_more_training.train import (
    METRICS_PATH,
    checkpoint_path,
    main as train_main,
)


def main():
    saved_steps = [
        step for step in (200_000, 250_000, 300_000)
        if checkpoint_path(step).is_file()
    ]

    if not saved_steps:
        raise FileNotFoundError(
            "No Experiment 12 checkpoint found. "
            "Expected the 200k or 250k checkpoint."
        )

    if not METRICS_PATH.is_file():
        raise FileNotFoundError(f"Missing {METRICS_PATH}")

    start_step = max(saved_steps)
    print(f"Resuming from: {checkpoint_path(start_step)}")

    # Preserve the old training log before the trainer rewrites it.
    backup = METRICS_PATH.with_name("metrics_before_resume.csv")

    if not backup.exists():
        shutil.copy2(METRICS_PATH, backup)
        print(f"Backed up metrics: {backup}")

    # Existing Experiment 12 trainer restores model, optimizer,
    # random states, and trains to 300k.
    train_main()


if __name__ == "__main__":
    main()
