import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sortedCopy

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sortedCopy([7, 2, 9, 4]), [2, 4, 7, 9])

    def test_case_1(self):
        self.assertEqual(sortedCopy([3]), [3])

    def test_case_2(self):
        self.assertEqual(sortedCopy([8, 8, 1, 1]), [1, 1, 8, 8])



if __name__ == "__main__":
    unittest.main()
