import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import partialSum

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(partialSum([100, 200, 300], 2), 300)
    def test_case_1(self):
        self.assertEqual(partialSum([7], 1), 7)
    def test_case_2(self):
        self.assertEqual(partialSum([5, 5, 5, 5], 0), 0)


if __name__ == "__main__":
    unittest.main()
