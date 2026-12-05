import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import clampValue

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(clampValue(1, 2, 8), 2)

    def test_case_1(self):
        self.assertEqual(clampValue(9, 2, 8), 8)

    def test_case_2(self):
        self.assertEqual(clampValue(5, 2, 8), 5)



if __name__ == "__main__":
    unittest.main()
