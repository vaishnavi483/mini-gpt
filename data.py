import torch
from tokenizer import CharTokenizer


def load_data(path="data/input.txt", train_frac=0.9):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(train_frac * len(data))
    return text, tok, data[:n], data[n:]


def get_batch(data, batch_size, block_size, device):
    
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    text, tok, train_data, val_data = load_data()
    print(f"Total characters : {len(text):,}")
    print(f"Vocab size       : {tok.vocab_size}")
    print(f"Vocab            : {''.join(tok.chars)!r}")
    print(f"Train tokens     : {len(train_data):,}")
    print(f"Val tokens       : {len(val_data):,}")

    x, y = get_batch(train_data, batch_size=4, block_size=8, device="cpu")
    print("\nExample batch x:\n", x)
    print("Example batch y (x shifted by 1):\n", y)

    # Show what the model learns: context -> target
    print("\nContext -> target pairs for first row:")
    for t in range(8):
        context = tok.decode(x[0, :t + 1].tolist())
        target = tok.decode([y[0, t].item()])
        print(f"  {context!r:12} -> {target!r}")