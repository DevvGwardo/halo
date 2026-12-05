import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sortedCopy

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sortedCopy([6, 4, 2]), [2, 4, 6])

    def test_no_mutation(self):
        v = [9, 0]
        sortedCopy(v)
        self.assertEqual(v, [9, 0])



if __name__ == "__main__":
    unittest.main()
