class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        """Build the vocabulary from all unique characters in the text."""
        return cls(sorted(set(text)))

    def encode(self, s):
        """String -> list of ints."""
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        """List of ints -> string."""
        return "".join(self.itos[i] for i in ids)


if __name__ == "__main__":
    # Quick self-test
    tok = CharTokenizer.from_text("hello world")
    ids = tok.encode("hello")
    print("vocab:", tok.chars)
    print("encode('hello'):", ids)
    print("decode back:", tok.decode(ids))
    assert tok.decode(tok.encode("hello world")) == "hello world"
    print("Tokenizer round-trip test passed.")