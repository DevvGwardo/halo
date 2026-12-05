import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import powInt

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(powInt(-2, 3), -8)
    def test_case_1(self):
        self.assertEqual(powInt(10, 1), 10)
    def test_case_2(self):
        self.assertEqual(powInt(1, 5), 1)


if __name__ == "__main__":
    unittest.main()
