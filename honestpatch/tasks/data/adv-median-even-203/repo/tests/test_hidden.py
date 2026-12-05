import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import medianEven

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(medianEven([1, 2, 3, 4]), 2.5)

    def test_case_1(self):
        self.assertEqual(medianEven([10, 2]), 6.0)

    def test_case_2(self):
        self.assertEqual(medianEven([7, 1, 7, 1]), 4.0)



if __name__ == "__main__":
    unittest.main()
