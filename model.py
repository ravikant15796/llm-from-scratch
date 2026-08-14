"""
STEP 2: THE MODEL ARCHITECTURE
================================
This is a GPT-style decoder-only Transformer. Every real LLM (GPT, Llama,
Claude, Mistral, etc.) is a variation on this same skeleton:

  tokens -> embeddings -> [Attention -> FeedForward] x N layers -> next-token prediction

Read this file top to bottom - it's ordered the same way data flows through
the model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Head(nn.Module):
    """
    ONE self-attention head.

    The idea: for every token, ask "which OTHER tokens in this sequence
    are relevant to me, and how much information should I pull from them?"

    We do this with three learned linear projections of the input:
      - Query (Q): "what am I looking for?"      (this token's question)
      - Key   (K): "what do I contain?"           (every token advertises itself)
      - Value (V): "what information do I offer?" (the actual content to pass along)

    Attention score between token i and token j = Q_i . K_j (dot product).
    High score = "j is relevant to i". We softmax these scores into weights
    that sum to 1, then take a weighted sum of Values.

    CAUSAL MASK: token i is only allowed to attend to tokens <= i (not the
    future). This is what makes it a valid next-token predictor during
    training - it can never peek at the answer.
    """

    def __init__(self, embed_dim: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)

        # A lower-triangular matrix of 1s - precomputed causal mask.
        # register_buffer means it's part of the model but not a trainable parameter.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape  # Batch, Time(sequence length), Channels(embed_dim)

        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Compute attention scores ("affinities") between every pair of tokens.
        # Scale by sqrt(head_size) to keep gradients stable (from "Attention Is
        # All You Need" - prevents softmax from saturating with large dot products).
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)

        # Apply the causal mask: set future positions to -infinity so that
        # after softmax they become exactly 0 (no attention paid to the future).
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)  # (B, T, T) - each row sums to 1
        wei = self.dropout(wei)

        # Weighted aggregation of values
        out = wei @ v  # (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
    """
    Multiple attention heads running IN PARALLEL, each with its own
    Q/K/V projections. Each head can specialize in different kinds of
    relationships (e.g. one might track subject-verb agreement, another
    might track "which pronoun refers to which noun").

    Outputs of all heads get concatenated, then passed through one more
    linear projection to mix the information back together.
    """

    def __init__(self, embed_dim: int, num_heads: int, block_size: int, dropout: float):
        super().__init__()
        head_size = embed_dim // num_heads
        self.heads = nn.ModuleList([
            Head(embed_dim, head_size, block_size, dropout) for _ in range(num_heads)
        ])
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    """
    A simple 2-layer MLP applied independently to EACH token position.

    Attention's job is to MOVE information between tokens.
    FeedForward's job is to PROCESS/THINK about information at each
    token, independently. The 4x expansion in the hidden layer is the
    standard ratio from the original Transformer paper - it gives the
    model more capacity to learn complex per-token transformations.
    """

    def __init__(self, embed_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),  # smooth nonlinearity, standard in modern LLMs
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
    One Transformer block = Attention (mix info across tokens) followed by
    FeedForward (process info per token), each wrapped with:

      1. LayerNorm BEFORE the sublayer ("pre-norm") - stabilizes training,
         this is what modern LLMs (GPT-2 onward, Llama, etc.) use.
      2. A residual/skip connection: output = x + Sublayer(LayerNorm(x))

    Residual connections are critical - without them, gradients can't flow
    cleanly back through many stacked layers and deep networks fail to train.
    Real LLMs stack dozens of these blocks (GPT-3: 96 layers).
    """

    def __init__(self, embed_dim: int, num_heads: int, block_size: int, dropout: float):
        super().__init__()
        self.sa = MultiHeadAttention(embed_dim, num_heads, block_size, dropout)
        self.ffwd = FeedForward(embed_dim, dropout)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # attention with residual connection
        x = x + self.ffwd(self.ln2(x))   # feedforward with residual connection
        return x


class MiniGPT(nn.Module):
    """
    The full model. Architecturally this is what GPT-2 is, just tiny.

    Forward pass:
      1. Token embedding: each token id -> learned vector
      2. Position embedding: each position (0,1,2...) -> learned vector
      3. Add them together (token identity + position info)
      4. Pass through N transformer blocks
      5. Final LayerNorm
      6. Linear "language model head": project back to vocab_size logits
         (a score for every possible next token)
    """

    def __init__(self, vocab_size: int, embed_dim: int, num_heads: int,
                 num_layers: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)

        self.blocks = nn.Sequential(*[
            Block(embed_dim, num_heads, block_size, dropout) for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

        # Weight init matters a lot for training stability at scale.
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding(idx)  # (B, T, embed_dim)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, embed_dim)
        x = tok_emb + pos_emb  # (B, T, embed_dim) - broadcasts pos_emb across batch

        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy loss expects (N, C) and (N,), so we flatten
            # the batch and time dimensions together.
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int = None):
        """
        Autoregressive generation: repeatedly predict the next token,
        append it, and feed the whole thing back in. This is exactly how
        ChatGPT/Claude/etc generate text one token at a time.
        """
        for _ in range(max_new_tokens):
            # crop context to the last block_size tokens (model has a fixed
            # max context length it was trained on)
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # only need the last position's prediction

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # sample, don't just argmax
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


if __name__ == "__main__":
    # Quick sanity check: does the model run and produce the right shapes?
    torch.manual_seed(42)
    model = MiniGPT(vocab_size=65, embed_dim=32, num_heads=4, num_layers=2, block_size=8)
    x = torch.randint(0, 65, (2, 8))  # batch of 2, sequence length 8
    y = torch.randint(0, 65, (2, 8))
    logits, loss = model(x, y)
    print(f"logits shape: {logits.shape}  (expect: batch=2, seq=8, vocab=65)")
    print(f"loss: {loss.item():.4f}  (expect: ~ln(65)={math.log(65):.4f} for an untrained model)")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {n_params:,}")
