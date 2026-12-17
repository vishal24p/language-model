
"""Generate text with the trained residual language model."""

from pathlib import Path

import torch

from attention import FourHeadPreLNLanguageModel
from tokenizer import Tokenizer


# Files stored in this Hugging Face repository
ROOT = Path(__file__).resolve().parent

TOKENIZER_PATH = ROOT / "tokenizer_model.json"
CHECKPOINT_PATH = ROOT / "model" / "exp13_prenorm_128d_300k.pt"


# Generation settings
MAX_NEW_TOKENS = 100
TEMPERATURE = 0.8
TOP_K = 50

device = "cuda" if torch.cuda.is_available() else "cpu"


# Load tokenizer
tokenizer = Tokenizer(TOKENIZER_PATH)


# Load the architecture recorded in the checkpoint.
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True,
)

config = checkpoint["config"]
architecture = checkpoint.get("architecture", "baseline")
if architecture != "residual_mlp_4head_prenorm":
    raise ValueError(f"Unknown architecture: {architecture}")
model = FourHeadPreLNLanguageModel(**config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# Check tokenizer compatibility
if tokenizer.vocab_size != config["vocab_size"]:
    raise ValueError("Tokenizer and model vocabulary sizes differ.")


@torch.inference_mode()
def generate(prompt):
    token_ids = tokenizer.encode(prompt)

    if not token_ids:
        return ""

    prompt_length = len(token_ids)

    for _ in range(MAX_NEW_TOKENS):
        # Keep only the most recent context tokens.
        context = token_ids[-config["context_length"]:]

        x = torch.tensor(
            [context],
            dtype=torch.long,
            device=device,
        )

        # Predict the next token.
        logits = model(x)[0, -1]

        # Apply temperature and top-k sampling.
        logits = logits / TEMPERATURE

        values, indices = torch.topk(logits, TOP_K)
        probabilities = torch.softmax(values, dim=-1)

        sampled = torch.multinomial(probabilities, 1)
        next_token = indices[sampled].item()

        if next_token == tokenizer.eot_id:
            break

        token_ids.append(next_token)

    return tokenizer.decode(token_ids[prompt_length:])


def main():
    print(f"Language model loaded ({architecture})")
    print(f"Checkpoint: {CHECKPOINT_PATH.name}")
    print(f"Device: {device}")
    print(f"Training steps: {checkpoint['train_steps']}")
    print(f"Vocabulary: {config['vocab_size']}")
    print(f"Context length: {config['context_length']}")
    print("\nType 'exit' to quit.")

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if prompt.lower() == "exit":
            break

        if prompt:
            print("Model:", generate(prompt))


if __name__ == "__main__":
    main()
