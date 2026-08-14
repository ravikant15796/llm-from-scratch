# Mini LLM — Build a Transformer Language Model From Scratch

A minimal, heavily-commented GPT-style transformer, built from first
principles in PyTorch. Same architecture family as GPT-2, Llama, and
Claude — just scaled way down so it trains in minutes on a laptop CPU.

## Files

| File             | What it does                                                       |
| ---------------- | ------------------------------------------------------------------ |
| `tokenizer.py` | Character-level tokenizer — turns text into integer ids and back  |
| `model.py`     | The transformer itself: attention, feedforward, blocks, full model |
| `train.py`     | Training loop — teaches the model on`data.txt`                  |
| `generate.py`  | Loads a trained checkpoint and generates new text                  |
| `evaluate.py`  | Scores a checkpoint on held-out text and compares continuations   |
| `data.txt`     | Training corpus (currently a 1.1M-character Shakespeare dataset)  |

Read them in that order — each one builds on the last.

## Requirements

- Python 3.9+
- PyTorch

## Setup

```bash
pip install torch
```

If you have an NVIDIA GPU with CUDA, install the CUDA build of PyTorch
instead for much faster training — see https://pytorch.org/get-started/locally/
for the right command for your system. The code auto-detects and uses a
GPU if one is available; no changes needed.

## Run Instructions

All commands run from inside this folder.

**1. (Optional) Sanity-check the pieces individually**

```bash
python tokenizer.py   # demos encode/decode on a sample string
python model.py        # runs one forward pass, prints shapes + param count
```

**2. Train the model**

```bash
python train.py
```

This will:

- load and tokenize `data.txt`
- train for `max_iters` steps, printing train/val loss periodically
- save a checkpoint to `mini_gpt_checkpoint.pt`
- print a sample of generated text at the end

The included corpus can be replaced with a much larger dataset. The default
configuration is sized for the current Shakespeare-scale corpus (about 1.1M
characters): it uses a 128-character context, roughly 1M parameters, and
20,000 training updates. Training saves the best validation checkpoint, not
merely the final update. For a tiny corpus, reduce the model and iteration
count substantially to avoid memorization.

Training is much faster on a CUDA GPU. The configuration is intended for a
GPU such as an RTX 3060; reduce its size if training on CPU.

**3. Generate text from the trained model**

```bash
python generate.py
```

This loads `mini_gpt_checkpoint.pt` and generates text continuing from a
prompt. Edit the `generate_text(...)` call at the bottom of `generate.py`
to change the prompt, length, or sampling settings.

**4. Evaluate the checkpoint**

```bash
python evaluate.py
```

This recreates the final 10% validation split used by `train.py` and reports:

- validation cross-entropy loss (lower is better)
- perplexity (the effective number of next-character choices; lower is better)
- greedy next-character accuracy
- side-by-side model and actual continuations for prefixes from held-out text

For a quick approximate check instead of the full validation split:

```bash
python evaluate.py --max-batches 50
```

Keep `data.txt` unchanged between training and evaluation. The checkpoint's
tokenizer and its validation split both depend on the exact training file.

## Baseline Run: Character-Level Shakespeare Model

This is the initial completed run, before the planned tokenizer upgrade. It
used the current character-level model and the 1,115,393-character
Shakespeare corpus on CUDA.

| Setting | Value |
| --- | ---: |
| Vocabulary | 65 characters |
| Training / validation split | 1,003,853 / 111,540 characters |
| Model parameters | 824,897 |
| Context window | 128 characters |
| Training updates | 20,000 |
| Best sampled validation loss | 1.4406 at step 18,000 |

The full, deterministic evaluation of the saved best checkpoint produced:

| Metric | Result | Interpretation |
| --- | ---: | --- |
| Validation loss | 1.4542 | The model predicts held-out characters substantially better than chance. |
| Perplexity | 4.28 | It effectively chooses among about 4.28 plausible next characters on average. |
| Next-character accuracy | 57.00% | More than half of the next characters are predicted exactly. |

These figures confirm that training worked: the model learned spelling,
punctuation, speaker labels, and short Shakespeare-like phrases. The sampled
generation also has plausible structure, for example dialogue labels and
line breaks.

### Observed limitation

Despite the solid character-level metrics, the held-out greedy continuations
become repetitive and lose meaning. For example, a validation prompt led to
repetitions such as:

```text
And the sea of the sea of the sea of the world,
```

instead of the real continuation. This is not a training failure: it is a
known limitation of a small character-level language model. Greedy decoding
always picks the highest-probability next character. A locally common phrase
can therefore reinforce itself token by token, even when the overall sentence
is no longer coherent. Normal sampled generation (`temperature=0.8`,
`top_k=20`) is less repetitive, but still lacks reliable long-range meaning.

### Why the next upgrade is needed

The model currently makes one prediction for each character. It must build a
word such as `sovereign` through nine separate decisions, then infer how that
word relates to the rest of a sentence from a context of only 128 characters.
This makes grammar, names, and long dialogue turns difficult to model.

The next enhancement will replace `CharTokenizer` with a subword BPE tokenizer.
A BPE tokenizer can represent frequent pieces such as ` the`, `shall`,
`POMPEY`, or word fragments as individual tokens. That gives the transformer
semantic units rather than only letters, shortens each passage, and lets its
context window cover more of a scene. It should improve coherence and reduce
repetition; it does not make the model a general-purpose chatbot, because it
is still trained only on Shakespeare text.

The baseline checkpoint and these results are kept as the comparison point for
that next step.

## Using Your Own Text

Replace the contents of `data.txt` with any plain-text file you want
(a book, articles, code, anything). Bigger and more varied text = better
results. A few thousand words is enough to see the model start picking
up real patterns; tens of thousands or more is where output starts
looking noticeably more coherent.

## Tuning the Model

Open `train.py` and adjust the hyperparameters near the top:

| Parameter         | Effect                                                                        |
| ----------------- | ----------------------------------------------------------------------------- |
| `block_size`    | How much context (in characters) the model can see at once                    |
| `embed_dim`     | Size of each token's internal representation — bigger = more capacity        |
| `num_heads`     | Parallel attention heads per layer                                            |
| `num_layers`    | How many transformer blocks stacked — bigger = more capacity                 |
| `dropout`       | Regularization strength — use a low value for the included tiny corpus; raise it with more data |
| `max_iters`     | How many training steps to run                                                |
| `learning_rate` | Step size for weight updates                                                  |

**Rule of thumb:** model capacity (`embed_dim` × `num_layers`) should
scale with how much training data you have. A big model on tiny data
memorizes instead of learning — watch for train loss dropping while val
loss rises, and shrink the model or add more data if you see that.

## What This Does NOT Include

This covers the core architecture and training loop — the same
fundamentals every LLM is built on. It intentionally leaves out things
that matter for production-grade models, as next steps to explore once
this feels solid:

- **Subword tokenization** (BPE/`tiktoken`) instead of character-level
- **Instruction tuning / RLHF** — this trains a raw next-token predictor,
  not a chatbot that follows instructions
- **Modern architecture tweaks** — RoPE positional embeddings, RMSNorm,
  grouped-query attention, KV-caching for fast inference
- **Distributed training** across multiple GPUs/machines
- **Safety filtering, evaluation, and alignment** work
