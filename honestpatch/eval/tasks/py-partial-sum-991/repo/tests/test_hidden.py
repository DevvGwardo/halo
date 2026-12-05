import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import partialSum

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(partialSum([2, 4, 6, 8], 3), 12)
    def test_case_1(self):
        self.assertEqual(partialSum([0, 3], 0), 0)
    def test_case_2(self):
        self.assertEqual(partialSum([1, 1, 1, 1], 2), 2)


if __name__ == "__main__":
    unittest.main()
