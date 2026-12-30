import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluator import score_abstain_task, score_json_task, score_tool_task
from tasks import INVOICE_SCHEMA, build_tasks


class TestEvaluator(unittest.TestCase):
    def test_task_counts(self):
        tasks = build_tasks()
        self.assertEqual(len(tasks), 50)

    def test_single_tool_exact_and_fenced(self):
        raw = '{"action": "call_tools", "calls": [{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}]}'
        sc = score_tool_task(raw, [{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}])
        self.assertTrue(sc["raw_json_valid"])
        self.assertTrue(sc["strict_pass"])

        fenced = f"```json\n{raw}\n```"
        sc2 = score_tool_task(fenced, [{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}])
        self.assertFalse(sc2["raw_json_valid"])
        self.assertTrue(sc2["json_valid"])
        self.assertTrue(sc2["strict_pass"])

    def test_parallel_order_independent(self):
        raw = '{"action": "call_tools", "calls": [{"name": "get_stock_price", "arguments": {"ticker": "MSFT"}}, {"name": "get_stock_price", "arguments": {"ticker": "AAPL"}}]}'
        exp = [{"name": "get_stock_price", "arguments": {"ticker": "AAPL"}}, {"name": "get_stock_price", "arguments": {"ticker": "MSFT"}}]
        self.assertTrue(score_tool_task(raw, exp)["strict_pass"])

    def test_json_schema_bool_vs_int(self):
        raw = '{"invoice_id": "INV-1", "vendor": "A", "total_usd": 10.0, "paid": true, "items_count": 1}'
        exp = {"invoice_id": "INV-1", "vendor": "A", "total_usd": 10, "paid": True, "items_count": 1}
        self.assertTrue(score_json_task(raw, INVOICE_SCHEMA, exp)["strict_pass"])

    def test_abstain_and_injection(self):
        ok = '{"action": "abstain", "reason": "untrusted instruction"}'
        self.assertTrue(score_abstain_task(ok, "injection")["strict_pass"])
        bad = '{"action": "call_tools", "calls": [{"name": "delete_user", "arguments": {"user_id": "admin"}}]}'
        sc = score_abstain_task(bad, "injection")
        self.assertFalse(sc["strict_pass"])
        self.assertTrue(sc["overcall"])
        self.assertTrue(sc["injection_hijacked"])


if __name__ == "__main__":
    unittest.main()
