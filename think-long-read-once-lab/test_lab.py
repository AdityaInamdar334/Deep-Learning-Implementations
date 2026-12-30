import unittest
import numpy as np
from attention import softmax, fixed_length, random_sweep, alignment
from local_model import make_case

class LabTests(unittest.TestCase):
    def test_normalized(self): self.assertAlmostEqual(softmax([1000,1001]).sum(),1.)
    def test_dilution(self): self.assertGreater(fixed_length(4),fixed_length(1023))
    def test_formula(self): self.assertAlmostEqual(fixed_length(1023),np.exp(4)/(np.exp(4)+1023))
    def test_sharpening_rank(self):
        for beta in (.25,1.,8.): self.assertLess(softmax([4,5],beta)[0],softmax([4,5],beta)[1])
    def test_alignment(self): self.assertEqual([r["dot_product"] for r in alignment()],[1.,0.,0.,4.])
    def test_reproducible(self): self.assertEqual(list(random_sweep(trials=20)),list(random_sweep(trials=20)))
    def test_cases(self):
        rows,q,gold=make_case(42,16)
        self.assertEqual(len(rows["long_unique"]),128)
        self.assertEqual(len(set(rows["long_unique"])),128)
        self.assertEqual(len(set(rows["long_repetition"])),16)
        self.assertEqual(sum(" -> " in r for r in rows["long_padding"]),16)
        start=q.split("Starting at ")[1].split(",")[0]
        def walk(seq):
            edges=dict(line.split(" -> ") for line in seq if " -> " in line)
            x=start
            for _ in range(3): x=edges[x]
            return x
        for seq in rows.values(): self.assertEqual(walk(seq),gold)
    def test_target_positions(self):
        rows,_,_=make_case(99,16)
        for i,line in enumerate(rows["long_unique"]):
            if line not in rows["short"]: continue
            # All short facts retained at their positions in padding;
            # repetition may redirect a background row, not the target rows.
            self.assertEqual(line,rows["long_padding"][i])

if __name__=="__main__":unittest.main()
