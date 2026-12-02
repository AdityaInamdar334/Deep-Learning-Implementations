import sys, unittest
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, str(Path(__file__).resolve().parent))
from workflow import research,analyze,write,run,validate
from lab import trial,prompt_accounting
class Tests(unittest.TestCase):
    def test_report(self): self.assertEqual(run('report','alpha'),'Project alpha: total $300.00. Source: alpha.')
    def test_tampered_evidence(self):
        with self.assertRaises(ValueError): validate(replace(research('alpha'),units=1))
    def test_tampered_analysis(self):
        with self.assertRaises(ValueError): write(replace(analyze(research('beta')),total='0'))
    def test_route(self):
        with self.assertRaises(ValueError): run('unknown','alpha')
    def test_oracle(self):
        for row in trial(200):
            if row['strategy']=='oracle': self.assertEqual(row['candidate_recall'],1)
            self.assertLessEqual(row['accuracy'],row['candidate_recall'])
    def test_accounting(self): self.assertEqual(prompt_accounting()['full'],15780);self.assertEqual(prompt_accounting()['isolated'],4130)
if __name__=='__main__':unittest.main()
