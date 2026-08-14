"""Evaluate a trained MiniGPT checkpoint on the held-out part of data.txt.

The validation split is deliberately recreated exactly as it is in train.py:
the final 10% of data.txt.  Do not edit data.txt after training before running
this script, otherwise the tokenizer and validation split will no longer match
the checkpoint.
"""

import argparse
import math

import torch
import torch.nn.functional as F

from model import MiniGPT


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MiniGPT on held-out text.")
    parser.add_argument("--checkpoint", default="mini_gpt_checkpoint.pt")
    parser.add_argument("--data", default="data.txt")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit evaluation batches for a faster, approximate result.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples", type=int, default=3)
    return parser.parse_args()


def validation_batches(data, block_size, batch_size, max_batches):
    """Yield non-overlapping validation chunks, including every full chunk."""
    starts = range(0, len(data) - block_size, block_size)
    batch = []
    yielded = 0
    for start in starts:
        batch.append(data[start : start + block_size + 1])
        if len(batch) == batch_size:
            stacked = torch.stack(batch)
            yield stacked[:, :-1], stacked[:, 1:]
            yielded += 1
            if max_batches is not None and yielded >= max_batches:
                return
            batch = []
    if batch and (max_batches is None or yielded < max_batches):
        stacked = torch.stack(batch)
        yield stacked[:, :-1], stacked[:, 1:]


@torch.no_grad()
def evaluate(model, val_data, block_size, batch_size, max_batches, device):
    total_nll = 0.0
    correct = 0
    tokens = 0
    batches = 0

    model.eval()
    for x, y in validation_batches(val_data, block_size, batch_size, max_batches):
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        total_nll += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        ).item()
        correct += (logits.argmax(dim=-1) == y).sum().item()
        tokens += y.numel()
        batches += 1

    loss = total_nll / tokens
    return loss, math.exp(loss), correct / tokens, tokens, batches


@torch.no_grad()
def print_validation_samples(model, val_data, itos, block_size, count, device):
    """Show greedy continuations from prefixes that belong to held-out text."""
    if count == 0:
        return

    prompt_length = min(48, block_size)
    continuation_length = 160
    max_start = len(val_data) - prompt_length - continuation_length
    starts = torch.linspace(0, max_start, steps=count, dtype=torch.long).tolist()

    print("\n--- Held-out continuation samples (greedy decoding) ---")
    for number, start in enumerate(starts, start=1):
        prompt = val_data[start : start + prompt_length].unsqueeze(0).to(device)
        predicted = model.generate(
            prompt, max_new_tokens=continuation_length, temperature=1.0, top_k=1
        )[0].tolist()
        reference = val_data[start : start + prompt_length + continuation_length].tolist()
        decode = lambda ids: "".join(itos[i] for i in ids)
        print(f"\nSample {number} prompt:\n{decode(prompt[0].tolist())!r}")
        print(f"Model continuation:\n{decode(predicted[prompt_length:])}")
        print(f"Actual continuation:\n{decode(reference[prompt_length:])}")


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    with open(args.data, "r", encoding="utf-8") as file:
        text = file.read()

    stoi, itos = checkpoint["stoi"], checkpoint["itos"]
    unknown = sorted(set(text) - set(stoi))
    if unknown:
        raise ValueError("data.txt contains characters absent from this checkpoint: " + repr("".join(unknown)))

    data = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    val_data = data[int(0.9 * len(data)) :]
    config = checkpoint["config"]
    model = MiniGPT(**config).to(device)
    model.load_state_dict(checkpoint["model_state"])

    loss, perplexity, accuracy, tokens, batches = evaluate(
        model, val_data, config["block_size"], args.batch_size, args.max_batches, device
    )
    scope = "approximate" if args.max_batches is not None else "full"
    print(f"Device: {device}")
    print(f"Validation characters: {len(val_data):,}")
    print(f"Evaluated: {tokens:,} next-character targets across {batches:,} batches ({scope})")
    print(f"Validation loss: {loss:.4f}")
    print(f"Perplexity: {perplexity:.2f}")
    print(f"Next-character accuracy: {accuracy:.2%}")
    print_validation_samples(model, val_data, itos, config["block_size"], args.samples, device)


if __name__ == "__main__":
    main()
