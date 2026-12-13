import unittest,io,json
from unittest.mock import patch
from benchmark import generate,TASKS
class Tests(unittest.TestCase):
    def test_stream(self):
        chunks=[{'choices':[{'delta':{'reasoning_content':'think'}}]}, {'choices':[{'delta':{'content':'answer'},'finish_reason':'stop'}]}, {'choices':[],'usage':{'completion_tokens':7,'completion_tokens_details':{'reasoning_tokens':3}}}]
        stream=io.BytesIO((''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)+'data: [DONE]\n').encode())
        with patch('benchmark.request',return_value=stream): r=generate('http://localhost','mock','test',100)
        self.assertEqual(r['answer'],'answer'); self.assertEqual(r['reasoning_tokens'],3); self.assertEqual(r['completion_tokens'],7); self.assertEqual(r['finish_reason'],'stop')
    def test_missing_usage(self):
        with patch('benchmark.request',return_value=io.BytesIO(b'data: [DONE]\n')): r=generate('http://localhost','mock','test',100)
        self.assertIsNone(r['completion_tokens']); self.assertIsNone(r['reasoning_tokens'])
    def test_cases_compile(self):
        for _,_,tests in TASKS: compile('\n'.join(tests),'tests','exec')
if __name__=='__main__': unittest.main()
