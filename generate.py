import argparse
import torch

from tokenizer import CharTokenizer
from model import BigramLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="results/bigram.pt")
    p.add_argument("--num_chars", type=int, default=500)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="results/samples_bigram.txt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    tok = CharTokenizer(ckpt["chars"])
    model = BigramLM(tok.vocab_size).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, args.num_chars, temperature=args.temperature)
    text = tok.decode(out[0].tolist())

    print(text)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(f"===== temperature={args.temperature}, seed={args.seed} =====\n")
        f.write(text + "\n\n")
    print(f"\n(appended to {args.out})")


if __name__ == "__main__":
    main()