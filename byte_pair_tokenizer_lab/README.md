# Byte-Pair Tokenization from Scratch

A CPU-only companion lab for understanding how a language model turns text into token IDs. Train a byte-level byte-pair encoding (BPE) vocabulary, inspect its merge rules, and compare compression on held-out text.

## Run

Requires Python 3.10 or newer. No packages or downloads are needed.

```bash
cd byte_pair_tokenizer_lab
python3 tokenizer.py
python3 tokenizer.py --vocab-size 300
python3 -m unittest discover -s tests -v
```

## How it works

1. Encode each training document as UTF-8 bytes, giving every byte an ID from 0 through 255.
2. Count adjacent token pairs within each document. Choose the most frequent pair, breaking ties by token ID.
3. Replace nonoverlapping occurrences from left to right with a new ID. Repeat until the vocabulary budget is reached or no pairs remain.
4. Encode new text by replaying the learned merges in order. Decode by concatenating the bytes represented by each ID and decoding UTF-8.

For example, training on `["ab", "ac"]` with a vocabulary size of 257 merges `a` and `b` into ID 256. The text `abac` then becomes `[256, 97, 99]`. The tokenizer can represent unseen Unicode text using its underlying bytes.

## Explore

- Compare the default vocabulary with 256 tokens, then increase the budget. Which held-out strings benefit?
- Replace the training documents with a different language. Compare the token counts for the same held-out strings.
- Add a document boundary test before changing the training loop. A pair must never be learned across two separate documents.

## Scope

This is an educational implementation. It does not include normalization, pre-tokenization, special tokens, or an optimized merge data structure. Merges may cross whitespace within a document. Arbitrary ID sequences may decode to invalid UTF-8. Token counts on this tiny corpus do not predict production tokenizer quality or model performance.

## Files

- `tokenizer.py` contains training, encoding, decoding, and the held-out demo.
- `tests/test_tokenizer.py` checks round trips, merge ordering, boundaries, and invalid IDs.

The original subword BPE approach is described in [Sennrich et al., 2016](https://aclanthology.org/P16-1162/). This lab uses a simplified byte-level variant.
