import unittest
from lab import PrefixCache, prompt, run_workload, toy_attention


class Tests(unittest.TestCase):
    def test_chain_blocks(self):
        c=PrefixCache(2,20)
        self.assertEqual(c.submit([1,2,3,4,5,6]).reused_tokens,0)
        self.assertEqual(c.submit([1,2,9,4,5,6]).reused_tokens,2)
        self.assertEqual(c.submit([1,2,3,4,5,6]).reused_tokens,6)

    def test_namespace(self):
        c=PrefixCache(2,20)
        c.submit([1,2,3,4],namespace="teamA")
        self.assertEqual(c.submit([1,2,3,4],namespace="teamB").reused_tokens,0)

    def test_partial_block(self):
        c=PrefixCache(4,20)
        c.submit([1,2,3,4,5,6])
        self.assertEqual(c.submit([1,2,3,4,5,7]).reused_tokens,4)

    def test_lru_zero_capacity(self):
        c=PrefixCache(2,0)
        c.submit([1,2,3,4])
        self.assertEqual(c.submit([1,2,3,4]).reused_tokens,0)
        self.assertEqual(len(c.blocks),0)

    def test_prompt_same_multiset(self):
        self.assertEqual(sorted(prompt(0,64)),sorted(prompt(0,8192)))

    def test_reference_counts(self):
        early=run_workload(100,64,16,2048)
        late=run_workload(100,8192,16,2048)
        self.assertEqual(early["new_prefill_positions"],825664)
        self.assertEqual(late["new_prefill_positions"],20992)
        self.assertEqual(late["reused_tokens"],811008)

    def test_toy_causality(self):
        r=toy_attention()
        self.assertLess(r["same_document_different_history_max_kv_difference_by_layer"][0],1e-12)
        self.assertGreater(r["same_document_different_history_max_kv_difference_by_layer"][1],1e-6)
        self.assertLess(max(r["same_prefix_different_suffix_max_kv_difference_by_layer"]),1e-12)


if __name__=="__main__":
    unittest.main()
