import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from compare_alerts import compare, counts


class Scenarios(unittest.TestCase):
    rows = json.loads((ROOT / 'reports/analysis.json').read_text())['sensitivity']

    def test_published_counts(self):
        self.assertEqual(list(compare(self.rows, 10)), [(0.3, 15, 9, 159), (0.12, 8, 55, 135)])

    def test_equal_cost(self):
        self.assertEqual([x[-1] for x in compare(self.rows, 1)], [24, 63])

    def test_invalid_penalty(self):
        with self.assertRaises(ValueError):
            list(compare(self.rows, 0))

    def test_inconsistent_metrics(self):
        with self.assertRaises(ValueError):
            counts(dict(self.rows[0], test_cost=0))
