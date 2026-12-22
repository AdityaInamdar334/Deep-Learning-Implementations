"""A small byte-level BPE tokenizer. Each training string is a separate document."""
from collections import Counter
import argparse


def merge_pair(tokens, pair, replacement):
    """Replace non-overlapping occurrences from left to right."""
    out, i = [], 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            out.append(replacement)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class BytePairTokenizer:
    def __init__(self, merges=()):
        self.merges = list(merges)
        self.pieces = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            if not (0 <= left < len(self.pieces) and 0 <= right < len(self.pieces)):
                raise ValueError("Merge references an unavailable token")
            self.pieces.append(self.pieces[left] + self.pieces[right])

    @classmethod
    def train(cls, documents, vocab_size=280):
        if vocab_size < 256:
            raise ValueError("vocab_size must include all 256 byte tokens")
        sequences = [list(doc.encode("utf-8")) for doc in documents]
        merges = []
        while 256 + len(merges) < vocab_size:
            counts = Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))
            if not counts:
                break
            # Lexicographic tie-breaking makes the learned vocabulary reproducible.
            pair = min(counts, key=lambda p: (-counts[p], p))
            token = 256 + len(merges)
            sequences = [merge_pair(seq, pair, token) for seq in sequences]
            merges.append(pair)
        return cls(merges)

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        for index, pair in enumerate(self.merges, start=256):
            tokens = merge_pair(tokens, pair, index)
        return tokens

    def decode(self, tokens):
        if any(not isinstance(t, int) or not 0 <= t < len(self.pieces) for t in tokens):
            raise ValueError("Invalid token ID")
        return b"".join(self.pieces[t] for t in tokens).decode("utf-8")


TRAIN = [
    "the model learns from examples", "the model reads the text",
    "a small model learns patterns", "the text contains repeated patterns",
    "we measure token counts", "we measure model quality",
    "the model reads examples", "a small model reads text",
]
HELD_OUT = [
    "the model learns patterns", "we measure text quality",
    "naïve café ☕", "東京の文章",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=280)
    args = parser.parse_args()
    tokenizer = BytePairTokenizer.train(TRAIN, args.vocab_size)
    print(f"Vocabulary: {len(tokenizer.pieces)} tokens; merges: {len(tokenizer.merges)}")
    print("text | UTF-8 bytes | BPE tokens")
    for text in HELD_OUT:
        tokens = tokenizer.encode(text)
        assert tokenizer.decode(tokens) == text
        print(f"{text} | {len(text.encode('utf-8'))} | {len(tokens)}")


if __name__ == "__main__":
    main()
