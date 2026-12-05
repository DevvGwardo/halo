import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import partialSum

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(partialSum([1, 2, 3, 4], 2), 3)
    def test_case_1(self):
        self.assertEqual(partialSum([5, 6, 7], 0), 0)
    def test_case_2(self):
        self.assertEqual(partialSum([0, 0, 0], 1), 0)


if __name__ == "__main__":
    unittest.main()
