import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import medianEven

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(medianEven([3, 8]), 5.5)

    def test_case_1(self):
        self.assertEqual(medianEven([1, 2, 3, 4, 5, 6]), 3.5)

    def test_case_2(self):
        self.assertEqual(medianEven([9, 9, 9, 9]), 9.0)



if __name__ == "__main__":
    unittest.main()
