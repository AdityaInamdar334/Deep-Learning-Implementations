import sys, unittest, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import *
class Tests(unittest.TestCase):
 def test_null(self): self.assertIsNone(parse(json.dumps(dataset()[0]['truth'])).customer_name)
 def test_extra(self):
  with self.assertRaises(ValidationError): parse(json.dumps(dict(dataset()[0]['truth'],extra=1)))
 def test_missing(self):
  with self.assertRaises(ValidationError): parse('{}')
 def test_wrong_valid(self): self.assertNotEqual(parse(mock(dataset()[0],'schema')).model_dump(),dataset()[0]['truth'])
 def test_metrics(self): self.assertEqual(evaluate(dataset(),lambda r:mock(r,'schema'))['valid'],1)
 def test_grammar(self): self.assertAlmostEqual(sum(grammar_example()['global_conditioned']),1)
