import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import maxOfThree

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(maxOfThree(1, 5, 3), 5)
    def test_case_1(self):
        self.assertEqual(maxOfThree(9, 2, 4), 9)
    def test_case_2(self):
        self.assertEqual(maxOfThree(0, 0, 1), 1)


if __name__ == "__main__":
    unittest.main()
