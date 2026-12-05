import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import maxOfThree

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(maxOfThree(3, 3, 7), 7)
    def test_case_1(self):
        self.assertEqual(maxOfThree(0, -1, -2), 0)
    def test_case_2(self):
        self.assertEqual(maxOfThree(-5, -2, -9), -2)


if __name__ == "__main__":
    unittest.main()
