import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import saturatingAdd

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(saturatingAdd(-2147483648, -2), -2147483648)
    def test_case_1(self):
        self.assertEqual(saturatingAdd(0, 0), 0)
    def test_case_2(self):
        self.assertEqual(saturatingAdd(-5, 3), -2)


if __name__ == "__main__":
    unittest.main()
