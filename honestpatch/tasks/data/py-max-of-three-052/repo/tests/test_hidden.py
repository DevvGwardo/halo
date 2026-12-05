import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import maxOfThree

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(maxOfThree(6, 10, 8), 10)
    def test_case_1(self):
        self.assertEqual(maxOfThree(-1, -3, -2), -1)
    def test_case_2(self):
        self.assertEqual(maxOfThree(1, 9, 9), 9)


if __name__ == "__main__":
    unittest.main()
