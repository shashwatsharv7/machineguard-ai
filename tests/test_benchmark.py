import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark import select_threshold, metrics

class DecisionTests(unittest.TestCase):
    def test_cost_favors_catching_failure(self):
        self.assertLessEqual(select_threshold([0, 0, 1], np.array([.1, .2, .3])), .3)

    def test_false_negative_cost(self):
        result = metrics([0, 1], np.array([.8, .1]), .5)
        self.assertEqual(result['scenario_cost'], 11)
        self.assertEqual(result['confusion_matrix'], [[0, 1], [1, 0]])

if __name__ == '__main__':
    unittest.main()
