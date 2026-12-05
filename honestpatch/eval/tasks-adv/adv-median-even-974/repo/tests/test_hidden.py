import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import medianEven

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(medianEven([1, 3]), 2.0)

    def test_case_1(self):
        self.assertEqual(medianEven([7, 9, 8, 6]), 7.5)

    def test_case_2(self):
        self.assertEqual(medianEven([2, 2, 4, 4]), 3.0)



if __name__ == "__main__":
    unittest.main()
