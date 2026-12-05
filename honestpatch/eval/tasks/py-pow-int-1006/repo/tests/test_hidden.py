import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import powInt

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(powInt(-4, 3), -64)
    def test_case_1(self):
        self.assertEqual(powInt(2, 10), 1024)
    def test_case_2(self):
        self.assertEqual(powInt(0, 0), 1)


if __name__ == "__main__":
    unittest.main()
