import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sumDigits

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sumDigits(0), 0)
    def test_case_1(self):
        self.assertEqual(sumDigits(-9), 9)
    def test_case_2(self):
        self.assertEqual(sumDigits(1001), 2)


if __name__ == "__main__":
    unittest.main()
