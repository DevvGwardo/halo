import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import partialSum

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(partialSum([2, 4, 6], 2), 6)
    def test_case_1(self):
        self.assertEqual(partialSum([1], 0), 0)
    def test_case_2(self):
        self.assertEqual(partialSum([3, 1, 4], 3), 8)


if __name__ == "__main__":
    unittest.main()
