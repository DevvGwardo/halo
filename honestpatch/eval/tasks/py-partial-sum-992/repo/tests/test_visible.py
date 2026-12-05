import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import partialSum

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(partialSum([8, 9], 1), 8)
    def test_case_1(self):
        self.assertEqual(partialSum([5, 5, 5], 0), 0)
    def test_case_2(self):
        self.assertEqual(partialSum([6, 7, 8, 9], 3), 21)


if __name__ == "__main__":
    unittest.main()
