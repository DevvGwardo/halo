import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sortedCopy

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sortedCopy([3, 1, 2]), [1, 2, 3])

    def test_case_1(self):
        self.assertEqual(sortedCopy([5, 4, 9, 1]), [1, 4, 5, 9])

    def test_case_2(self):
        self.assertEqual(sortedCopy([7]), [7])



if __name__ == "__main__":
    unittest.main()
