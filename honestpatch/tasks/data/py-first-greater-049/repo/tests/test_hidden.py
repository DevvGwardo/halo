import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import firstGreater

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(firstGreater([5, 5, 6], 5), 2)
    def test_case_1(self):
        self.assertEqual(firstGreater([1, 2, 3], 2), 2)
    def test_case_2(self):
        self.assertEqual(firstGreater([8, 8], 8), None)


if __name__ == "__main__":
    unittest.main()
