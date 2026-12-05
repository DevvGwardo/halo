import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sortedCopy

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sortedCopy([8, 3, 5, 1]), [1, 3, 5, 8])

    def test_case_1(self):
        self.assertEqual(sortedCopy([2, 2]), [2, 2])

    def test_case_2(self):
        self.assertEqual(sortedCopy([9, 0]), [0, 9])



if __name__ == "__main__":
    unittest.main()
