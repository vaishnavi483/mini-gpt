import argparse
import json
import math
import time

import torch
import matplotlib
matplotlib.use("Agg")                 # save plots without a display
import matplotlib.pyplot as plt

from data import load_data, get_batch
from model import BigramLM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--block_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--eval_interval", type=int, default=300)
    p.add_argument("--eval_iters", type=int, default=200)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", type=str, default="results/bigram")
    return p.parse_args()


@torch.no_grad()
def estimate_loss(model, train_data, val_data, args, device):
    """Average loss over many batches — much less noisy than one batch."""
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    _, tok, train_data, val_data = load_data()
    model = BigramLM(tok.vocab_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
    print(f"Expected starting loss (random guess) = ln({tok.vocab_size}) = "
          f"{math.log(tok.vocab_size):.3f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    start = time.time()

    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, args, device)
            history.append({"step": step, **losses})
            print(f"step {step:5d} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | {time.time() - start:.1f}s")
        if step == args.steps:
            break

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Save checkpoint (with vocab so generate.py can rebuild the tokenizer)
    torch.save({
        "model_state": model.state_dict(),
        "chars": tok.chars,
        "config": vars(args),
    }, f"{args.out}.pt")

    with open(f"{args.out}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Loss curve
    steps = [h["step"] for h in history]
    plt.figure(figsize=(7, 4))
    plt.plot(steps, [h["train"] for h in history], label="train")
    plt.plot(steps, [h["val"] for h in history], label="val")
    plt.axhline(math.log(tok.vocab_size), linestyle="--", color="gray",
                label="random guess")
    plt.xlabel("step"); plt.ylabel("cross-entropy loss")
    plt.title("Bigram baseline — loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("results/loss_curve.png", dpi=150)

    print(f"\nFinal: train {history[-1]['train']:.4f}, val {history[-1]['val']:.4f}")
    print(f"Saved: {args.out}.pt, {args.out}_history.json, results/loss_curve.png")


if __name__ == "__main__":
    main()