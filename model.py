"""
Language models, from simplest to full GPT.

  BigramLM      - Milestone 1: each character predicts the next using only itself
  AttentionLM   - Milestone 2: one causal self-attention head (sees all previous chars)
  GPT           - Milestone 3: full transformer (multi-head attention, feed-forward,
                  residual connections, LayerNorm, stacked blocks, dropout)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageModel(nn.Module):
    """Shared generate() for every model. Subclasses set self.block_size."""
    block_size = None   # None = no context limit (bigram)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            # The model can only look at the last block_size characters
            idx_cond = idx if self.block_size is None else idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature      # last position only
            if top_k is not None:
                # Keep only the top_k most likely characters
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def lm_loss(logits, targets):
    B, T, C = logits.shape
    return F.cross_entropy(logits.view(B * T, C), targets.view(B * T))


# ---------------------------------------------------------------------------
# Milestone 1: Bigram
# ---------------------------------------------------------------------------
class BigramLM(LanguageModel):
    def __init__(self, vocab_size):
        super().__init__()
        # Row i of this table = scores for the character that follows character i
        self.token_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_table(idx)                    # (B, T, vocab)
        loss = None if targets is None else lm_loss(logits, targets)
        return logits, loss


# ---------------------------------------------------------------------------
# Milestone 2: Self-attention
# ---------------------------------------------------------------------------
class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular mask: position t may only see positions 0..t
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                   # (B, T, hs)
        q = self.query(x)                                 # (B, T, hs)
        # How much each position should attend to every other position
        wei = q @ k.transpose(-2, -1) * k.size(-1) ** -0.5   # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)                                 # (B, T, hs)
        return wei @ v                                    # (B, T, hs)


class AttentionLM(LanguageModel):
    

    def __init__(self, vocab_size, n_embd=64, block_size=32):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)   # what the character is
        self.pos_emb = nn.Embedding(block_size, n_embd)   # where it is in the sequence
        self.sa_head = Head(n_embd, n_embd, block_size)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)         # (B, T, n_embd)
        x = self.sa_head(x)                               # (B, T, n_embd)
        logits = self.lm_head(x)                          # (B, T, vocab)
        loss = None if targets is None else lm_loss(logits, targets)
        return logits, loss


# ---------------------------------------------------------------------------
# Milestone 3: Full GPT (transformer)
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # join the heads
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) then computation (feed-forward).
    Residual connections (x + ...) and LayerNorm keep deep networks trainable."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(LanguageModel):
    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4,
                 block_size=64, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        # Small random starting weights help training start smoothly
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None if targets is None else lm_loss(logits, targets)
        return logits, loss


# ---------------------------------------------------------------------------
def build_model(name, vocab_size, cfg):
    """Create a model by name using settings from a config dict."""
    if name == "bigram":
        return BigramLM(vocab_size)
    if name == "attention":
        return AttentionLM(vocab_size, n_embd=cfg["n_embd"], block_size=cfg["block_size"])
    if name == "gpt":
        return GPT(vocab_size, n_embd=cfg["n_embd"], n_head=cfg["n_head"],
                   n_layer=cfg["n_layer"], block_size=cfg["block_size"],
                   dropout=cfg["dropout"])
    raise ValueError(f"Unknown model: {name}")


if __name__ == "__main__":
    # Shape test for every model
    cfg = {"n_embd": 64, "n_head": 4, "n_layer": 2, "block_size": 16, "dropout": 0.0}
    x = torch.randint(0, 65, (4, 16))
    for name in ["bigram", "attention", "gpt"]:
        m = build_model(name, 65, cfg)
        logits, loss = m(x, x)
        n_params = sum(p.numel() for p in m.parameters())
        out = m.generate(torch.zeros((1, 1), dtype=torch.long), 20)
        print(f"{name:10s} logits {tuple(logits.shape)}  loss {loss.item():.3f}  "
              f"params {n_params:,}  generated {out.shape[1]} tokens")
    print("All model shape tests passed.")