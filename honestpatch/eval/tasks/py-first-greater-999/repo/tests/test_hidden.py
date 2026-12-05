import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import firstGreater

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(firstGreater([4, 4, 4], 4), None)
    def test_case_1(self):
        self.assertEqual(firstGreater([8, 9], 8), 1)
    def test_case_2(self):
        self.assertEqual(firstGreater([5], 4), 0)


if __name__ == "__main__":
    unittest.main()
