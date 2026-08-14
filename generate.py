"""
STEP 4: INFERENCE / GENERATION
================================
Load a trained checkpoint and generate text from it. This is what happens
"under the hood" every time you send a message to any LLM chat product -
your prompt gets tokenized, fed through the model, and the model samples
one token at a time from its predicted probability distribution.
"""

import torch
from model import MiniGPT

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load("mini_gpt_checkpoint.pt", map_location=device, weights_only=False)
config = checkpoint["config"]
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

model = MiniGPT(**config).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()


def encode(s):
    unknown = sorted(set(s) - set(stoi))
    if unknown:
        raise ValueError(
            "Prompt contains characters absent from the training corpus: "
            + repr("".join(unknown))
        )
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


def generate_text(prompt: str, max_new_tokens: int = 200, temperature: float = 0.8, top_k: int = 20):
    if not prompt:
        raise ValueError("Provide a non-empty prompt from the training corpus.")
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return decode(out[0].tolist())


if __name__ == "__main__":
    print(generate_text("The ", max_new_tokens=200))
