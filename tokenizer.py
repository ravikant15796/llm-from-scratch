"""
STEP 1: TOKENIZATION
=====================
Real LLMs use subword tokenizers (BPE - Byte Pair Encoding), like GPT's
tiktoken. But to keep things maximally transparent for learning, we start
with a CHARACTER-level tokenizer: every unique character is one token.

This is not how production LLMs work, but it removes a layer of complexity
so you can focus on the transformer architecture first. Once you understand
the model, swapping in a real BPE tokenizer (e.g. via `tiktoken` or
`sentencepiece`) is a drop-in replacement — the model doesn't care.
"""

class CharTokenizer:
    def __init__(self, text: str):
        # Find every unique character in the training text
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)

        # Two lookup tables: char -> integer id, and id -> char
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> list[int]:
        """Turn a string into a list of integer token ids."""
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        """Turn a list of integer token ids back into a string."""
        return "".join(self.itos[i] for i in ids)


if __name__ == "__main__":
    # quick demo
    sample_text = "hello world, this is a tiny LLM tutorial!"
    tok = CharTokenizer(sample_text)
    print(f"Vocab size: {tok.vocab_size}")
    print(f"Vocab: {tok.stoi}")

    encoded = tok.encode("hello")
    print(f"'hello' -> {encoded}")
    print(f"decoded back -> '{tok.decode(encoded)}'")
