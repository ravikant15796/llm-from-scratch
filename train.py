"""
STEP 3: TRAINING
==================
This is where the model actually learns. The core loop is:

  1. Grab a random batch of text chunks from the training data
  2. Feed input chunks into the model, get predictions for the NEXT token
     at every position
  3. Compare predictions to the actual next tokens (cross-entropy loss)
  4. Backpropagate: compute how much each of the model's ~30k parameters
     contributed to the error
  5. Nudge every parameter slightly in the direction that reduces the error
     (this is what the Adam optimizer does)
  6. Repeat thousands of times

This is EXACTLY what happens when OpenAI/Anthropic/etc train GPT-4 or
Claude - just at a scale of trillions of tokens and hundreds of billions
of parameters instead of a few thousand characters and 30k parameters.
The algorithm is identical; only the scale differs.
"""

import copy

import torch
from model import MiniGPT
from tokenizer import CharTokenizer

# ---- Hyperparameters ----
# These control model size and training behavior. Real LLMs have the same
# knobs, just cranked up massively (embed_dim=12288, num_layers=96 for GPT-3).
batch_size = 32         # reduce if this exceeds your GPU memory
block_size = 128        # Shakespeare dialogue benefits from a longer context
embed_dim = 128         # enough capacity for the 1.1M-character corpus
num_heads = 4            # attention heads per layer
num_layers = 4            # how many transformer blocks stacked
dropout = 0.1             # regularize the larger model on this corpus
learning_rate = 6e-4
min_learning_rate = 1e-4
warmup_iters = 500
max_iters = 20_000
eval_interval = 500
eval_iters = 50

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)

# ---- Load and tokenize data ----
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharTokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

# Train/validation split - we hold out 10% to check the model isn't just
# memorizing the training text (overfitting).
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

print(f"Vocab size: {tokenizer.vocab_size}")
print(f"Total characters: {len(data)}  (train: {len(train_data)}, val: {len(val_data)})")
print(f"Device: {device}")


def get_batch(split: str):
    """
    Sample a random batch of (input, target) pairs.

    For input chunk "hello worl", the target chunk is "ello world"
    (shifted by exactly one character) - at every position, the target
    is simply "what comes next". This is the entire supervision signal
    for language modeling - no human labels needed, the text labels itself.
    """
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def get_learning_rate(iteration: int) -> float:
    """Linear warmup followed by cosine decay gives fast, stable convergence."""
    if iteration < warmup_iters:
        return learning_rate * (iteration + 1) / warmup_iters

    progress = (iteration - warmup_iters) / max(1, max_iters - warmup_iters)
    cosine_decay = 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * progress)).item())
    return min_learning_rate + cosine_decay * (learning_rate - min_learning_rate)


@torch.no_grad()
def estimate_loss(model):
    """Average loss over several batches, for both train and val splits.
    Averaging reduces noise so we can see the real training trend."""
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        block_size=block_size,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}\n")

    # AdamW: the standard optimizer for training transformers. It adapts
    # the learning rate per-parameter and includes weight decay for
    # regularization (helps prevent overfitting).
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)
    best_val_loss = float("inf")
    best_model_state = None

    for iter in range(max_iters):
        for param_group in optimizer.param_groups:
            param_group["lr"] = get_learning_rate(iter)

        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss(model)
            print(
                f"step {iter:5d} | lr {get_learning_rate(iter):.2e} "
                f"| train loss {losses['train']:.4f} | val loss {losses['val']:.4f}"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                best_model_state = copy.deepcopy(model.state_dict())
                print(f"  New best validation checkpoint (loss {best_val_loss:.4f})")

        xb, yb = get_batch("train")

        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()       # compute gradients (backpropagation)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()      # update weights

    # The final update is not necessarily the best one.  Restore the model
    # chosen by held-out validation before saving and generating from it.
    model.load_state_dict(best_model_state)

    # Save the trained model + tokenizer vocab so we can generate text later
    # without retraining.
    torch.save({
        "model_state": model.state_dict(),
        "stoi": tokenizer.stoi,
        "itos": tokenizer.itos,
        "config": {
            "vocab_size": tokenizer.vocab_size,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "block_size": block_size,
            "dropout": dropout,
        }
    }, "mini_gpt_checkpoint.pt")
    print(f"\nSaved best checkpoint to mini_gpt_checkpoint.pt (val loss {best_val_loss:.4f})")

    # Generate a sample to see what the model learned
    print("\n--- Sample generation ---")
    # eval() is essential here: otherwise dropout stays active and makes the
    # sample needlessly noisy.  Use a real prefix rather than an arbitrary id.
    model.eval()
    prompt = "Once upon a time, "
    context = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=20)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
