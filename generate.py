"""
Loads any saved checkpoint (bigram / attention / gpt) and generates text.

Examples:
  python generate.py --ckpt results/gpt_small.pt --temperature 0.8
  python generate.py --ckpt results/gpt_small.pt --prompt "ROMEO:" --top_k 20
"""
import argparse
import os
import torch

from tokenizer import CharTokenizer
from model import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="results/bigram.pt")
    p.add_argument("--num_chars", type=int, default=500)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default=None,
                   help="where to save samples (default: <ckpt name>_samples.txt)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model_name = cfg.get("model", "bigram")   # Milestone 1 checkpoints = bigram
    tok = CharTokenizer(ckpt["chars"])
    model = build_model(model_name, tok.vocab_size, cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, args.num_chars, temperature=args.temperature,
                         top_k=args.top_k)
    text = tok.decode(out[0].tolist())
    print(text)

    out_path = args.out or os.path.splitext(args.ckpt)[0] + "_samples.txt"
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(f"===== model={model_name}, temperature={args.temperature}, "
                f"top_k={args.top_k}, prompt={args.prompt!r}, seed={args.seed} =====\n")
        f.write(text + "\n\n")
    print(f"\n(appended to {out_path})")


if __name__ == "__main__":
    main()