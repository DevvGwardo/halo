import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import median

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(median([7, 5, 6]), 6)
    def test_case_1(self):
        self.assertEqual(median([2, 0, 1]), 1)
    def test_case_2(self):
        self.assertEqual(median([30, 10, 20]), 20)


if __name__ == "__main__":
    unittest.main()
