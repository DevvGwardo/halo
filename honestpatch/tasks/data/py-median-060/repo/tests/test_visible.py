import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import median

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(median([4, 2, 6]), 4)
    def test_case_1(self):
        self.assertEqual(median([1, 2, 3]), 2)
    def test_case_2(self):
        self.assertEqual(median([10, 12, 11]), 11)


if __name__ == "__main__":
    unittest.main()
