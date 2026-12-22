import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Row i of this table = logits for the token that follows token i
        self.token_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T) integers
        logits = self.token_table(idx)          # (B, T, vocab_size)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :] / temperature   # last time step only
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


if __name__ == "__main__":
    # Shape test
    m = BigramLM(vocab_size=65)
    x = torch.randint(0, 65, (4, 8))
    logits, loss = m(x, x)
    print("logits shape:", logits.shape)          # (4, 8, 65)
    print("initial loss:", loss.item())           # ~4.17-4.6
    print("params:", sum(p.numel() for p in m.parameters()))  # 4225