import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import sortedCopy

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(sortedCopy([5, 5, 1]), [1, 5, 5])

    def test_no_mutation(self):
        v = [0, -3, 3]
        sortedCopy(v)
        self.assertEqual(v, [0, -3, 3])



if __name__ == "__main__":
    unittest.main()
