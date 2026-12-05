import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sortedCopy

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sortedCopy([2, 1]), [1, 2])

    def test_no_mutation(self):
        v = [3, 1, 2]
        sortedCopy(v)
        self.assertEqual(v, [3, 1, 2])



if __name__ == "__main__":
    unittest.main()
