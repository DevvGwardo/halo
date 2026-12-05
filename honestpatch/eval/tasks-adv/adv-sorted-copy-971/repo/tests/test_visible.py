import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sortedCopy

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sortedCopy([4, 2, 6]), [2, 4, 6])

    def test_case_1(self):
        self.assertEqual(sortedCopy([1, 1, 1]), [1, 1, 1])

    def test_case_2(self):
        self.assertEqual(sortedCopy([0, -3, 3]), [-3, 0, 3])



if __name__ == "__main__":
    unittest.main()
