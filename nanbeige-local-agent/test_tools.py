import unittest
from tools import execute_tool

class ToolsTest(unittest.TestCase):
    def test_sales(self):
        self.assertEqual(execute_tool("get_sales", {"month":"march"})["total"],3750)
    def test_calculation(self):
        self.assertEqual(execute_tool("calculate", {"operation":"divide","a":1250,"b":2500})["result"],0.5)
    def test_unknown(self):
        with self.assertRaises(ValueError): execute_tool("shell", {})
    def test_extra(self):
        with self.assertRaises(ValueError): execute_tool("get_sales", {"month":"march","extra":1})
    def test_zero(self):
        with self.assertRaises(ValueError): execute_tool("calculate", {"operation":"divide","a":1,"b":0})
    def test_document(self):
        self.assertIn("30 days",execute_tool("read_document", {"name":"refund_policy"})["content"])

if __name__ == "__main__": unittest.main()
