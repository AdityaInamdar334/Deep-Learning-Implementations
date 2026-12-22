import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer import BytePairTokenizer, merge_pair


class TokenizerTests(unittest.TestCase):
    def test_roundtrip_unicode_and_empty(self):
        tokenizer = BytePairTokenizer.train(["hello hello", "café café"], 270)
        for text in ["", "hello", "café", "東京 ☕", "a\x00b"]:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_nonoverlapping(self):
        self.assertEqual(merge_pair([1, 1, 1, 1, 1], (1, 1), 256), [256, 256, 1])

    def test_documents_do_not_join(self):
        self.assertEqual(BytePairTokenizer.train(["a", "b"], 257).merges, [])

    def test_ties_and_replay(self):
        tokenizer = BytePairTokenizer.train(["ab", "ac"], 257)
        self.assertEqual(tokenizer.merges, [(97, 98)])
        self.assertEqual(tokenizer.encode("abac"), [256, 97, 99])
        self.assertEqual(BytePairTokenizer(tokenizer.merges).encode("abac"), [256, 97, 99])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            BytePairTokenizer.train([], 255)
        with self.assertRaises(ValueError):
            BytePairTokenizer([(256, 1)])
        with self.assertRaises(ValueError):
            BytePairTokenizer().decode([-1])


if __name__ == "__main__":
    unittest.main()
